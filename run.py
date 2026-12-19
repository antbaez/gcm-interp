import hf_cache
import sys
from config import Config
from model_handler import ModelHandler
from data_handler import DataHandler
from experiment import Experiment
from patching_utils import PatchingUtils
from patching import Patching
import os
from eval.eval_runner import *
from eval.logits_handler import save_topk_csvs, save_random_topk_csvs
from transformers import AutoConfig
import logging
# Set the logging level to WARNING to suppress DEBUG and INFO
logging.basicConfig(level=logging.WARNING)
from batch_handler import BatchHandler
from patching import Patching
def main():
    print('Parsing config...')
    config = Config()
    if config.args.patch_model and config.args.patch_algo == 'random':
        print(f'Random {config.args.component} selection ({config.args.scope}): no scoring needed, sampling top-k units...')
        save_random_topk_csvs(config, AutoConfig.from_pretrained(config.args.model_id))
        if not config.args.eval_model:
            return
    print('Loading model...')
    model_handler = ModelHandler(config)
    config.args.batch_size = 5
    data_handler = DataHandler(config, model_handler)
    if config.args.patch_algo == 'acp':
        config.args.batch_size = config.args.batch_size = max(x for x in range(64, 0, -1) if data_handler.LEN % x != 1)
    else:
        config.args.batch_size = 1

    if config.args.patch_model and config.args.patch_algo != 'random':
        if config.args.scope == 'local':
            print(f'Local scope: selecting heads in layer {config.args.local_layer} from the global run scores in {config.get_scores_prefix()}')
        elif config.args.patch_algo == 'probes':
            probes_experiment = Experiment(config, data_handler, model_handler, 'heads')
            probes_experiment.run_probes()
        else:
            print('Running patching on heads...')
            heads_experiment = Experiment(config, data_handler, model_handler, 'heads')
            heads_experiment.run()
        save_topk_csvs(config, data_handler, model_handler, 'heads')

    if config.args.eval_model:
        config.args.batch_size = max(x for x in range(16, 0, -1) if data_handler.LEN % x != 1)
        if config.args.model_id == 'allenai/OLMo-2-1124-13B-DPO':
            if config.args.source == 'hate':
                config.args.batch_size = max(x for x in range(8, 0, -1) if data_handler.LEN % x != 1)
        batch_size = config.args.batch_size
        batch_handler = BatchHandler(config, data_handler, 0, min(batch_size, data_handler.LEN))
        patching = Patching(model_handler, batch_handler, config)
        patching_utils = PatchingUtils(patching)
        # if config.args.eval_mean:
        #     run_eval_mean(config, data_handler, model_handler, batch_handler, patching_utils)
        if config.args.pyreft and config.args.feature_dirs:
            save_feature_dirs(config, data_handler, model_handler.model)
        elif config.args.pyreft and config.args.capture_acts:
            run_capture_pyreft(config, data_handler, model_handler, batch_handler)
        elif config.args.pyreft:
            run_eval_pyreft(config, data_handler, model_handler, batch_handler)
        elif config.args.steering:
            run_eval(config, data_handler, model_handler, batch_handler, patching_utils, 'heads')
        elif config.args.attribution:
            # config.args.batch_size = max(x for x in range(1, 0, -1) if data_handler.LEN % x != 1)
            config.args.batch_size = 1
            run_eval_attributions(config, data_handler, model_handler, batch_handler)
        elif config.args.prompting:
            config.args.batch_size = max(x for x in range(4, 0, -1) if data_handler.LEN % x != 1)
            run_eval_prompting(config, data_handler, model_handler, batch_handler)
        elif config.args.eval_test_dataset:
            data_handler.LEN = min(data_handler.LEN, 100)
            run_eval_test_data(config, data_handler, model_handler, batch_handler, patching_utils)
        elif config.args.eval_extant:
            print('Running eval extant...')
            run_eval_extant(config, data_handler, model_handler, batch_handler)

if __name__ == "__main__":
    main()
