import logging
import torch
import argparse
import os

from datetime import datetime
from core.configs import cfg
from core.utils import *
from core.model import build_model
from core.data import build_loader
from core.optim import build_optimizer
from core.adapter import build_adapter
from tqdm import tqdm
from setproctitle import setproctitle
import torch.distributed as dist
import torch.multiprocessing as mp


def testTimeAdaptation(cfg):
    logger = logging.getLogger("TTA.test_time")
    model = build_model(cfg)
    optimizer = build_optimizer(cfg)
    tta_adapter = build_adapter(cfg)
    tta_model = tta_adapter(cfg, model, optimizer)
    tta_model.cuda()

    loader, processor = build_loader(cfg, cfg.CORRUPTION.DATASET, cfg.CORRUPTION.TYPE, cfg.CORRUPTION.SEVERITY)
    tbar = tqdm(loader)

    total_batches = 0
    total_samples = 0

    for batch_id, data_package in enumerate(tbar):
        data, label, domain = data_package["image"], data_package['label'], data_package['domain']

        if len(label) == 1:
            logger.debug(f"Skipping batch {batch_id} with single sample")
            continue

        data, label = data.cuda(), label.cuda()

        try:
            output = tta_model(data)

            predict = torch.argmax(output, dim=1)
            accurate = (predict == label)

            processor.process(accurate, domain)

            total_batches += 1
            total_samples += len(label)

            if batch_id % 10 == 0:
                tbar.set_postfix(
                    acc=processor.cumulative_acc(),
                    samples=total_samples
                )

        except Exception as e:
            logger.error(f"Error processing batch {batch_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

    processor.calculate()
    logger.info(f"All Results\n{processor.info()}")
        
def main():
    parser = argparse.ArgumentParser("Pytorch Implementation for Test Time Adaptation!")
    parser.add_argument(
        '-cfg',
        '--config-file',
        metavar="FILE",
        default="",
        help="path to dataset and adapter config file",
        type=str)
    parser.add_argument(
        '-ocfg',
        '--order-config-file',
        metavar="FILE",
        default="",
        help="path to order config file",
        type=str)
    parser.add_argument(
        'opts',
        help='modify the configuration by command line',
        nargs=argparse.REMAINDER,
        default=None)

    args = parser.parse_args()

    if len(args.opts) > 0:
        args.opts[-1] = args.opts[-1].strip('\r\n')

    torch.backends.cudnn.benchmark = True

    cfg.merge_from_file(args.config_file)
    if args.order_config_file != "":
        cfg.merge_from_file(args.order_config_file)
    cfg.merge_from_list(args.opts)

    ds = cfg.CORRUPTION.DATASET
    adapter = cfg.ADAPTER.NAME
    setproctitle(f"TTA:{ds}:{adapter}")

    output_dir = os.path.join(
        cfg.OUTPUT_DIR,
        adapter,
        ds
    )
    mkdir(output_dir)
    cfg.OUTPUT_DIR = output_dir
    cfg.freeze()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{adapter}_{timestamp}.log"
    logger = setup_logger('TTA', cfg.OUTPUT_DIR, 0, filename=log_filename)

    logger.info(args)
    if args.order_config_file != "":
        logger.info(f"Loaded order configuration file:  \n\t{args.order_config_file}")
    logger.info(f"Loaded configuration file: \n\t{args.config_file}")
    logger.info("Running with config:\n{}".format(cfg))

    set_random_seed(cfg.SEED)

    testTimeAdaptation(cfg)

if __name__ == "__main__":
    main()
