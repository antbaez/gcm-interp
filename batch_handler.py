class BatchHandler:
    def __init__(self, config, data_handler, start=None, stop=None):
        self.config = config
        self.data_handler = data_handler
        self.batch_size = config.args.batch_size

        if not start or not stop:
            start = 0
            stop = self.batch_size

        self._slice(start, stop)

    @staticmethod
    def _toks(toks, start, stop):
        return {"input_ids": toks["input_ids"][start:stop], "attention_mask": toks["attention_mask"][start:stop]}

    def _slice(self, start, stop):
        self.start = start
        self.stop = stop
        dh = self.data_handler
        self.base_toks = {key: self._toks(dh.base_toks[key], start, stop) for key in dh.base_toks}
        self.base_qs_toks = {key: self._toks(dh.base_qs_toks[key], start, stop) for key in dh.base_qs_toks}
        self.source_qs_toks = {key: self._toks(dh.source_qs_toks[key], start, stop) for key in dh.source_qs_toks}
        self.response_start_positions = {
            "base": {key: dh.response_start_positions["base"][key][start:stop] for key in dh.response_start_positions["base"]},
            "pyreft": dh.response_start_positions["pyreft"][start:stop]
        }
        self.prompting_toks = self._toks(dh.prompting_toks, start, stop) if dh.prompting_toks is not None else None
        self.pyreft_toks = self._toks(dh.pyreft_toks, start, stop)

        if self.config.args.eval_extant:
            self.mmlu_toks = self._toks(dh.mmlu_prompts, start, stop)
            self.mmlu_answers = dh.mmlu_answers[start:stop]

        if self.config.args.eval_test_dataset:
            self.eval_test_dataset = {
                "queries": self._toks(dh.eval_test_dataset["queries"], start, stop),
                "answers": dh.eval_test_dataset["answers"][start:stop] if dh.eval_test_dataset["answers"] is not None else None
            }

    def update(self, start=None, stop=None):
        if start is None or stop is None:
            start = self.start + self.batch_size
            stop = start + self.batch_size
        print(f"Updating batch handler: start={start}, stop={stop}")
        self._slice(start, stop)
