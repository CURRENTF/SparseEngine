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
