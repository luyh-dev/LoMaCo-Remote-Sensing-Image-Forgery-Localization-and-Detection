"""Local LoReV checkpoint inventory, loading checks and CUDA evaluation."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def evaluation_data(train, entry, split):
    dataset = entry['dataset']
    args = train.dataset_args(dataset)
    data_root = Path(read(ROOT / 'configs/datasets.json')[dataset])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    if not data_root.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {data_root}')
    if dataset in ('HRCUS_fake', 'RS-TOR'):
        from hrcus_data import HRCUS
        manifest_path = ROOT / entry['manifest']
        manifest = read(manifest_path)
        return args, HRCUS(data_root, manifest['splits'][split]), manifest['counts'][split], 'real'
    if split != 'test':
        raise ValueError('This experiment has no independent validation split')
    args.dir_data = str(data_root.parent)
    args.data_train_dir = data_root.name
    args.loveda_root = str(data_root)
    return args, train.make_dataset(args, train=False), train.split_counts(args, False), 'gt'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list', 'check', 'test'])
    parser.add_argument('--run', help='Experiment number printed by list, or final for the selected RS-TOR model')
    parser.add_argument('--split', choices=['test', 'val'], default='test')
    opt = parser.parse_args()
    runs = {str(entry['id']): entry for entry in read(ROOT/'configs/runs.json')}
    final = read(ROOT/'configs/RS-TOR_final.json')
    if opt.action == 'list':
        for i, entry in runs.items():
            print(i, entry['primary'], '+', entry['review'])
        print('final', final['localization_model'], final['localization_epoch'], '+ MIRCD head',
              final['classification_epoch'], 'threshold', final['fake_probability_threshold'])
        return
    if opt.run is not None and opt.run != 'final' and opt.run not in runs:
        parser.error('Invalid run number')
    if opt.action == 'test' and opt.run is None:
        parser.error('test requires --run; select an explicit experiment')
    sys.path.insert(0, str(ROOT/'scripts'))
    import torch
    torch.set_num_threads(2)
    if opt.run == 'final':
        from rs_tor_mircd_final import run_final
        final_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        run_final(final, opt.action, opt.split, final_device)
        return
    import train_scratch_cascade as train
    device = 'cuda' if opt.action == 'test' else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for original evaluation implementation')
    selected = [runs[opt.run]] if opt.run is not None else runs.values()
    primary, reviewer, _ = train.initialize(train.dataset_args(), 0, device=device)
    report = []
    for entry in selected:
        for key, module in [('primary', primary), ('review', reviewer)]:
            ck = torch.load(ROOT/entry[key], map_location='cpu', weights_only=True, mmap=True)
            module.load_state_dict(ck['model'], strict=True)
            del ck
        reviewer.config.s_lo, reviewer.config.s_hi = entry['similarity_range']
        print('STRICT LOAD OK', entry['name'], flush=True)
        report.append(dict(run=entry['name'], strict_load=True))
        if opt.action == 'test':
            if entry['dataset'] == 'RS-TOR':
                from rstor_cascade_review import evaluate
            else:
                from scratch_cascade_review import evaluate
            dataset = entry['dataset']
            args, ds, counts, real_group = evaluation_data(train, entry, opt.split)
            out = ROOT/'runs'/dataset/(entry['name']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            out.mkdir(parents=True)
            primary.eval(); reviewer.eval()
            with torch.inference_mode():
                evaluate(out, args, primary, reviewer, ds, counts, real_group, opt.split)
            (out/'source_run.json').write_text(json.dumps(entry,indent=2),encoding='utf-8')
            print('RESULTS', out)
    if opt.action == 'check':
        if opt.run is None:
            from rs_tor_mircd_final import run_final
            report.append(run_final(final, 'check', opt.split, torch.device('cpu')))
        (ROOT/'configs/load_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()
