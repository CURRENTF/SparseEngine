from types import SimpleNamespace

import torch

from sparseengine.engine.cache_manager.draft_kv import DraftKVSpec, RingDraftKVStore, SharedSlotDraftKVStore
from sparseengine.engine.sequence import Sequence
from test_prefix_cache import _make_standard_manager_for_prefix


def test_radix_reattaches_draft_payload_in_original_slots():
    manager = _make_standard_manager_for_prefix(block_size=4)
    spec = DraftKVSpec(1, 1, 1, torch.float32, block_size=3)
    store = SharedSlotDraftKVStore(spec, 2)
    store.bind_to_cache_manager(manager)
    first = Sequence([1, 2, 3, 4])
    slots = manager._allocate(first.seq_id, 4)
    pos = torch.arange(4)
    keys = pos.float().reshape(4, 1, 1)
    store.write_prefill_kv([first], [keys], [-keys], torch.tensor([0, 4]), pos, slots)
    manager._record_prefix_materialization(first, first.token_ids, slots)
    manager.on_forward_end([first], is_prefill=True)
    manager.free_seq(first.seq_id)
    store.free_seq(first.seq_id)
    second = Sequence([1, 2, 3, 4, 5])
    manager.refresh_prefix_cache_hit(second)
    manager._attach_prefix_cache_if_needed(second)
    view = store.prepare_draft_attention_view([second], 3)
    assert torch.equal(view.page_table[0, :4], slots)
    assert torch.equal(view.k_cache[0, slots.long()], keys)
    assert view.write_slots.min() >= manager.config.num_kvcache_slots
    assert view.k_cache.nbytes + view.v_cache.nbytes == (
        store.exact_reserved_bytes() + manager.config.num_kvcache_slots * store.extra_bytes_per_target_slot()
    )
    manager.free_seq(second.seq_id)
    store.reset_after_warmup()
    assert not store.has_context(second.seq_id)


def test_ring_floor_wrap_scratch_and_row_reuse():
    store = RingDraftKVStore(DraftKVSpec(1, 1, 1, torch.float32, block_size=4), 1, 7)
    store.bind_to_cache_manager(SimpleNamespace(device=torch.device("cpu")))
    seq = SimpleNamespace(seq_id=2)
    for start, end in [(53, 56), (56, 72), (72, 207)]:
        pos = torch.arange(start, end)
        values = pos.float().view(-1, 1, 1)
        store.write_span(seq.seq_id, start, pos, [values], [-values], None)
        view = store.prepare_draft_attention_view([seq], 4)
        slots = view.page_table[0, :-4].long()
        assert torch.equal(view.k_cache[0, slots].flatten(), torch.arange(max(53, end - 7), end))
        assert not torch.isin(view.write_slots, slots).any()
        assert view.k_cache.nbytes + view.v_cache.nbytes == store.exact_reserved_bytes()
    store.free_seq(seq.seq_id)
    assert not store.has_context(seq.seq_id)
    assert store.can_verify_batch([SimpleNamespace(seq_id=99)], 4)


def test_mtp_prefix_slots_reuse_shifted_latents_and_reset_hidden_carry():
    from sparseengine.engine.speculative.mtp import MTPProposer

    manager = _make_standard_manager_for_prefix(block_size=4)
    spec = DraftKVSpec(1, 1, 0, torch.float32, is_mla=True, mla_dim=1, carry_hidden_size=1)
    store = SharedSlotDraftKVStore(spec, 1)
    store.bind_to_cache_manager(manager)
    model = SimpleNamespace(
        mtp_layer=SimpleNamespace(latent_dim=1, self_attn=SimpleNamespace(mla_attention=None),
                                  project_kv_only=lambda x, prev, pos, rope: x + prev),
        model=SimpleNamespace(embed_tokens=lambda ids: ids[:, None].float(), rotary_emb=None),
        lm_head=None,
    )
    draft = MTPProposer(model=model, store=store, num_speculative_tokens=2, device=torch.device("cpu"))
    first = Sequence([1, 2, 3, 4])
    slots = manager._allocate(first.seq_id, 4)
    for start in (0, 2):
        part = slice(start, start + 2)
        hidden = torch.tensor(first.token_ids[part]).float().view(-1, 1) * 10
        draft.ingest(first, start, first.token_ids[part], hidden, slots[part])
    manager._record_prefix_materialization(first, first.token_ids, slots)
    manager.on_forward_end([first], is_prefill=True)
    manager.free_seq(first.seq_id)
    store.free_seq(first.seq_id)
    second = Sequence([1, 2, 3, 4, 5, 6])
    manager.refresh_prefix_cache_hit(second)
    manager._attach_prefix_cache_if_needed(second)
    tail = manager._allocate(second.seq_id, 2)
    draft.ingest(second, 4, [5, 6], torch.tensor([[50.], [60.]]), tail)
    view = store.prepare_draft_attention_view([second], 2)
    assert view.kv_seqlens.tolist() == [6]
    context = view.page_table[0, :4].long()
    assert torch.equal(context, torch.cat((slots[1:], tail[1:])))
    assert view.k_cache[0, context, 0].tolist() == [12, 23, 34, 56]
    assert torch.equal(view.page_table[0, 4:6], view.write_slots)
    assert store.previous_hidden(second.seq_id, 6).item() == 60
    assert store.previous_hidden(second.seq_id, 5) is None
    assert view.k_cache.nbytes + store.valid.nbytes + store.carry_hidden.nbytes == (
        store.exact_reserved_bytes() + manager.config.num_kvcache_slots * store.extra_bytes_per_target_slot()
    )
    store.reset_after_warmup()
    assert store.previous_hidden(second.seq_id, 6) is None


def test_verify_capacity_reclaims_saturated_radix_prefix_slots():
    """Catches permanent speculative bypass when Radix prefix blocks fill all free slots."""
    import numpy as np
    from sparseengine.engine.speculative.verify_runner import VerifyGraphBuffers

    manager = _make_standard_manager_for_prefix(block_size=4)
    manager.row_logical_lens = np.zeros((2,), dtype=np.int32)
    manager._seq_prefix_cached_cursor = {}
    manager._num_free_slots = 12
    manager.config.num_kvcache_slots = 12
    manager.free_slots_stack = torch.arange(12, dtype=torch.int32)

    # Cache an 8-token completed sequence so 8 slots sit in evictable Radix blocks.
    cached = Sequence([10, 11, 12, 13, 14, 15, 16, 17])
    cached_slots = manager._allocate(cached.seq_id, 8)
    manager._record_prefix_materialization(cached, cached.token_ids, cached_slots)
    manager.on_forward_end([cached], is_prefill=True)
    manager.free_seq(cached.seq_id)

    # Active sequence consumes the remaining 4 slots -> raw free slots = 0!
    active = Sequence([1, 2, 3, 4])
    active_slots = manager._allocate(active.seq_id, 4)
    manager._record_prefix_materialization(active, active.token_ids, active_slots)
    manager.on_forward_end([active], is_prefill=True)
    active.append_token(99)
    assert manager.num_free_slots == 0

    # Unpinned cached prefix holds 8 reclaimable slots -> verify_width=4 MUST be allowed.
    assert manager.can_verify_speculative_batch([active], verify_width=4)
    assert not manager.can_verify_speculative_batch([active], verify_width=9)

    buf = VerifyGraphBuffers.allocate(
        batch_capacity=1, verify_width=4, device=torch.device("cpu"), pin_memory=False
    )
    manager.prepare_verify_graph_step(
        [active],
        [[5, 6, 7]],
        verify_width=4,
        input_ids=buf.input_ids,
        positions=buf.positions,
        slot_mapping=buf.slot_mapping,
        context_lens=buf.context_lens,
        req_indices=buf.req_indices,
        active_mask=buf.active_mask,
        host_input_ids=buf.host_input_ids,
        host_positions=buf.host_positions,
        host_context_lens=buf.host_context_lens,
        host_req_indices=buf.host_req_indices,
        host_active_mask=buf.host_active_mask,
        publish_slots_outside_graph=True,
    )
    # Commit 2 retained slots (reject 2) -> the 2 rejected slots must return to free pool.
    committed = manager.commit_verify_step([active], [2], [[4, 5]])
    assert len(committed) == 1 and int(committed[0].numel()) == 2
    assert manager.num_free_slots == 2
    assert int(manager.row_seq_lens[manager.seq_id_to_row[active.seq_id]]) == 6

    # Once remaining cached block is also evicted/consumed, pinned active block cannot be evicted.
    manager._take_device_slots(6)  # takes 2 free + evicts remaining 4-slot cached block
    assert manager.num_free_slots == 0
    assert not manager.can_verify_speculative_batch([active], verify_width=4)


def test_runtime_state_verify_capacity_counts_mixed_prefix_reclaimable_slots():
    """Catches mixed GDN+Radix prefix coordinator saturation bypassing speculative verify."""
    import numpy as np
    from sparseengine.engine.runtime_state import RuntimeState

    manager = _make_standard_manager_for_prefix(block_size=4)
    manager.prefix_cache = None  # Mixed mode delegates Radix storage to coordinator.
    manager.enable_prefix_caching = False
    manager.row_logical_lens = np.zeros((2,), dtype=np.int32)
    manager._num_free_slots = 4
    manager.free_slots_stack = torch.arange(4, dtype=torch.int32)
    seq = Sequence([1, 2, 3, 4])
    manager._allocate(seq.seq_id, 4)
    seq.append_token(99)
    assert manager.num_free_slots == 0

    coordinator = SimpleNamespace(
        prefix_cache_block_size=16,
        step_reclaimable_slots=lambda: 8,
    )
    state = RuntimeState(SimpleNamespace(max_model_len=16), manager, prefix_cache_coordinator=coordinator)
    assert state.can_verify_speculative_batch([seq], verify_width=4)
    assert not state.can_verify_speculative_batch([seq], verify_width=9)
    assert state.max_verifiable_width([seq], max_width=9) == 8


def test_draft_capacity_clips_width_and_keeps_forced_row_in_verify_batch():
    import numpy as np
    from sparseengine.engine.runtime_state import RuntimeState
    from sparseengine.engine.speculative.controller import SpeculativeController
    from sparseengine.engine.speculative.suffix_proposer import SuffixProposer
    from sparseengine.sampling_params import SamplingParams

    manager = _make_standard_manager_for_prefix(block_size=4)
    manager.enable_prefix_caching = False
    manager.prefix_cache = None
    manager.row_logical_lens = np.zeros((2,), dtype=np.int32)
    manager._num_free_slots = 24
    active = Sequence([1, 2, 3, 1, 2, 3, 1, 2])
    forced = Sequence([5, 6, 5, 6], SamplingParams(
        max_tokens=4, ignore_eos=True, benchmark_forced_token_ids=(7, 8, 9, 10),
    ))
    manager._allocate(active.seq_id, len(active))
    manager._allocate(forced.seq_id, len(forced))
    state = RuntimeState(SimpleNamespace(max_model_len=16), manager)
    controller = SpeculativeController(
        proposer=SuffixProposer(num_speculative_tokens=7),
        max_batch_size=2, runtime_state=state, available_widths=(2, 4, 8),
    )
    assert state.max_verifiable_width([active, forced], max_width=8) == 6
    assert state.max_verifiable_width([active, forced], max_width=8, reserved_decode_slots=1) == 5
    result = controller.propose_for_batch([active, forced])
    assert result.verify_width == 4
    assert result.draft_tokens[0]
    assert result.draft_tokens[1] == []
    assert controller.stats.bypass_steps == 0
