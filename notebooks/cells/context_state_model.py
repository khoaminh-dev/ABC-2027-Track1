BaseStreamWindowDataset = StreamWindowDataset
BaseFallTemporalNet = FallTemporalNet
CTX_BASE_MODEL_CONFIG = copy.deepcopy(MODEL_CONFIG)


class ContextWindowDataset(BaseStreamWindowDataset):
    def __init__(self, *args, context_paths=None, context_scaler=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_paths = CTX_PATHS if context_paths is None else context_paths
        self.context_scaler = CTX_SCALER if context_scaler is None else context_scaler
        # Compact descriptors only (~0.7 GiB total); no persistent mmap handles.
        self.context_arrays = {}

    def _window(self, sid, input_start, core_length, sampling):
        sample = super()._window(sid, input_start, core_length, sampling)
        if sid not in self.context_arrays:
            values = np.load(self.context_paths[sid], allow_pickle=False)
            if values.shape != (self.by_id[sid]["frames"], len(self.context_scaler["mean"])):
                raise ValueError("Context alignment mismatch")
            self.context_arrays[sid] = ctx_standardize(values, self.context_scaler)
        values = self.context_arrays[sid]
        left, right = max(0, input_start), min(len(values), input_start + INPUT_FRAMES)
        context = np.zeros((INPUT_FRAMES, values.shape[1]), np.float32)
        context[left - input_start:right - input_start] = values[left:right]
        sample["context"] = torch.from_numpy(context.T.copy())
        return sample


class ContextFallNet(BaseFallTemporalNet):
    def __init__(self, config):
        super().__init__(config)
        self.use_context = bool(config.get("use_context", False))
        if self.use_context:
            width = config.get("context_width", 32)
            self.context_encoder = nn.Sequential(
                nn.Conv1d(config["context_features"], width, 1), nn.GELU(),
                TemporalBlock(width, 1, config["dropout"]),
                TemporalBlock(width, 2, config["dropout"]),
                ChannelLayerNorm(width), nn.Conv1d(width, config["hidden_channels"], 1),
            )
            # Small learnable residual contribution, no copied trained baseline.
            self.context_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, context=None):
        batch, radars, channels, frames, bins = x.shape
        if (radars, channels, bins) != (3, 2, 368):
            raise ValueError("Unexpected radar input")
        encoded = self.encoder(x.reshape(batch * radars, channels, frames, bins))
        features = self.fusion(encoded.permute(0, 1, 3, 2).reshape(batch, -1, frames))
        if self.use_context:
            if context is None or context.shape[0] != batch or context.shape[-1] != frames:
                raise ValueError("Missing/misaligned context")
            features = features + self.context_gain * self.context_encoder(context)
        return self.head(self.temporal(features)).squeeze(1)


StreamWindowDataset = ContextWindowDataset
FallTemporalNet = ContextFallNet
