class Context:
    def __init__(self):
        self.attention_validation_scope = object()
        self.is_prefill = False
        self.cu_seqlens_q = None
        self.verify_width = 1
        self.verify_projection_rows = 0
        self.verify_decode_attention = False
        self.capture_hidden_layer_ids = None
        self.captured_hidden_states = None
        self.now_layer_idx = 0
        self.cache_manager = None
        self.recurrent_state_manager = None
        self.sparse_controller = None
        self.sparse_config = None
        self.seqs = None
        self.decode_mid_o = None
        self.decode_mid_o_logexpsum = None
        self.multimodal_image_groups = None
        self.moe_token_capacity = None
        self.moe_token_sizes = None


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cache_manager=None,
    seqs=None,
    recurrent_state_manager=None,
    *,
    moe_token_metadata=(None, None),
    verify_width: int = 1,
    capture_hidden_layer_ids=None,
):
    """Start a forward step, retaining allocated decode workspace until reset."""
    _CONTEXT.attention_validation_scope = object()
    _CONTEXT.is_prefill = is_prefill
    _CONTEXT.cu_seqlens_q = cu_seqlens_q
    _CONTEXT.verify_width = int(verify_width)
    _CONTEXT.verify_projection_rows = 0
    _CONTEXT.verify_decode_attention = False
    _CONTEXT.capture_hidden_layer_ids = capture_hidden_layer_ids
    _CONTEXT.captured_hidden_states = [] if capture_hidden_layer_ids else None
    _CONTEXT.now_layer_idx = 0
    _CONTEXT.cache_manager = cache_manager
    _CONTEXT.recurrent_state_manager = recurrent_state_manager
    _CONTEXT.sparse_controller = None
    _CONTEXT.sparse_config = None
    _CONTEXT.seqs = seqs
    _CONTEXT.multimodal_image_groups = None
    _CONTEXT.moe_token_capacity, _CONTEXT.moe_token_sizes = moe_token_metadata


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
