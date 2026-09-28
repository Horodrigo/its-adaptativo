"""Comparação controlada BCE versus DKT+, com teste reservado por aluno.

python -m backend.kt.experiment --output-dir ../revisoes/experimento/execucao
Não substitui os pesos servidos pela API nem avalia o teste reservado.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.kt.model import DKTModel
from backend.kt.train import (
    DKTDataset, collate_fn, dkt_loss_vectorized, dkt_plus_regularizers,
    evaluate_metrics,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def load_students(path: Path):
    """Mantém IDs e ordena interações; recusa ambiguidade em uma mesma ordem."""
    students = defaultdict(list)
    counts = Counter()
    seen = set()
    order_labels = {}
    last = {}
    with path.open(encoding='latin-1', newline='') as f:
        reader = csv.DictReader(f)
        if not {'user_id', 'skill_name', 'correct', 'order_id'} <= set(reader.fieldnames or []):
            raise ValueError('Cabeçalho inválido')
        for row in reader:
            counts['rows'] += 1
            uid, skill = row['user_id'].strip(), row['skill_name'].strip()
            if not uid or skill.lower() in {'', 'nan', 'none'}:
                counts['missing_user_or_skill'] += 1
                continue
            try:
                correct, order = float(row['correct']), float(row['order_id'])
                if not math.isfinite(order) or not order.is_integer() or correct not in (0., 1.):
                    raise ValueError()
            except ValueError:
                counts['invalid_label_or_order'] += 1
                continue
            order, correct = int(order), int(correct)
            key = (uid, order)
            if key in order_labels:
                if order_labels[key] == (skill, correct):
                    counts['duplicates_removed'] += 1
                    continue
                raise ValueError('Ordem ambígua/multihabilidade: necessário definir protocolo antes de treinar')
            order_labels[key] = (skill, correct)
            if uid in last and order < last[uid]:
                counts['out_of_order_rows'] += 1
            last[uid] = order
            students[uid].append((order, skill, correct))
            counts['valid_rows'] += 1
    result = {}
    for uid, events in students.items():
        if len(events) < 2:
            counts['students_below_min_length'] += 1
            continue
        result[uid] = sorted(events, key=lambda e: e[0])
    counts['eligible_students'] = len(result)
    return result, dict(counts)


def split_students(ids, seed):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_train, n_val = int(len(ids) * .70), int(len(ids) * .15)
    parts = {'train': ids[:n_train], 'validation': ids[n_train:n_train+n_val], 'test': ids[n_train+n_val:]}
    if any(not v for v in parts.values()):
        raise ValueError('Alunos insuficientes para três partições')
    return parts


def prepare(csv_path: Path, output: Path, split_seed=42, max_len=200):
    if max_len < 2:
        raise ValueError('max_len deve ser >= 2')
    students, audit = load_students(csv_path)
    parts = split_students(students, split_seed)
    # Vocabulário aprendido apenas nos prefixos efetivamente usados no treino.
    skills = sorted({s for uid in parts['train'] for _, s, _ in students[uid][:max_len]})
    skill_map = {s: i for i, s in enumerate(skills)}
    sequences, stats = {}, {}
    for part, ids in parts.items():
        seqs, unknown, truncated, events_retained = [], 0, 0, 0
        for uid in ids:
            events = students[uid]
            truncated += max(0, len(events)-max_len)
            prefix = events[:max_len]
            unknown += sum(s not in skill_map for _, s, _ in prefix)
            seq = [(skill_map[s], c) for _, s, c in prefix if s in skill_map]
            if len(seq) >= 2:
                seqs.append(seq)
                events_retained += len(seq)
        if unknown:
            # Não conecta eventos separados por habilidade desconhecida silenciosamente.
            raise ValueError(f'{part}: {unknown} eventos fora do vocabulário de treino; revisar protocolo')
        sequences[part] = seqs
        stats[part] = {'students': len(ids), 'sequences': len(seqs), 'events_used': events_retained,
                       'next_step_targets': sum(len(s)-1 for s in seqs), 'events_truncated': truncated,
                       'unknown_skill_events': unknown}
    manifest = {
        'schema_version': 1, 'dataset_sha256': digest(csv_path), 'split_seed': split_seed,
        'fractions': {'train': .70, 'validation': .15, 'test': .15},
        'ordering': 'sort user IDs, shuffle with random.Random(split_seed); order_id within student',
        'min_seq_len': 2, 'max_seq_len': max_len, 'truncation': 'first max_seq_len events per student',
        'skill_vocabulary': 'only retained training prefixes; fail on unknown held-out skill',
        'skill_map': skill_map, 'student_ids': parts, 'audit': audit, 'partitions': stats,
        'sequence_sha256': {k: object_digest(v) for k, v in sequences.items()},
        'test_policy': 'reserved; no evaluation in BCE versus DKT+ experiment',
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'split.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Partição existente diverge dos dados/parâmetros; use outra pasta')
    else:
        write_json(path, manifest)
    return manifest, sequences


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_variant(output: Path, manifest, sequences, config, variant):
    run_dir = output / variant
    run_dir.mkdir(exist_ok=False)  # nunca sobrescrever uma execução anterior
    seed = config['train_seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    device = torch.device('cpu')
    k = len(manifest['skill_map'])
    model = DKTModel(k, hidden_size=config['hidden_size'], num_layers=1, dropout=config['dropout']).to(device)
    initial_sha = state_digest(model)
    # Gerador exclusivo para lotes: independente do dropout e dos termos da loss.
    generator = torch.Generator().manual_seed(seed)
    train_ds = DKTDataset(sequences['train'], k, manifest['max_seq_len'])
    val_ds = DKTDataset(sequences['validation'], k, manifest['max_seq_len'])
    # Cache dos tensores em CPU evita reconstrução repetida de one-hot em cada época.
    train_dl = DataLoader([train_ds[i] for i in range(len(train_ds))], batch_size=config['batch_size'],
                          shuffle=True, generator=generator, collate_fn=collate_fn)
    val_dl = DataLoader([val_ds[i] for i in range(len(val_ds))], batch_size=config['batch_size'],
                        shuffle=False, collate_fn=collate_fn)
    weights = [0., 0., 0.] if variant == 'bce' else [.10, .003, 3.0]
    settings = {**config, 'variant': variant, 'lambda_r': weights[0], 'lambda_w1': weights[1], 'lambda_w2': weights[2],
                'device': 'cpu', 'num_layers': 1, 'optimizer': 'AdamW', 'scheduler': 'ReduceLROnPlateau on validation BCE',
                'scheduler_factor': .5, 'scheduler_patience': max(config['patience']//3, 2),
                'checkpoint_selection': 'maximum validation AUC', 'threshold': .5,
                'regularizer_mask': 'all real current events; adjacent real events for waviness',
                'initial_state_sha256': initial_sha, 'split_sha256': digest(output/'split.json'),
                'dataset_sha256': manifest['dataset_sha256'], 'num_skills': k,
                'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                             'numpy': np.__version__, 'scikit-learn': version('scikit-learn')},
                'source_sha256': {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name('train.py'), Path(__file__).with_name('model.py')]}}
    write_json(run_dir/'config.json', settings)
    write_json(run_dir/'dkt_skill_map.json', manifest['skill_map'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5,
                                                         patience=settings['scheduler_patience'])
    best_auc, best, stale = -1., None, 0
    started = time.perf_counter()
    for epoch in range(1, config['epochs']+1):
        tick = time.perf_counter()
        model.train()
        sums = Counter()
        batch_order_sha = hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()
        for x, skills, targets, mask, lengths in train_dl:
            optimizer.zero_grad(set_to_none=True)
            probs = model(x)
            bce = dkt_loss_vectorized(probs, skills, targets, mask)
            regularizers = (probs.new_zeros(()),)*3
            if variant == 'dkt_plus':
                hot = x.argmax(dim=2)
                valid = torch.arange(x.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
                regularizers = dkt_plus_regularizers(probs, hot//2, (hot%2).float(), valid)
            loss = bce + sum(w*r for w, r in zip(weights, regularizers))
            if not torch.isfinite(loss):
                raise RuntimeError('Loss não finita; execução interrompida')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            optimizer.step()
            n = int(mask.sum())
            sums['targets'] += n
            sums['bce'] += float(bce.detach())*n
            sums['objective'] += float(loss.detach())*n
        metrics = evaluate_metrics(model, val_dl, device)
        if 'auc' not in metrics or not math.isfinite(metrics['auc']):
            raise RuntimeError('AUC de validação indisponível')
        lr_used = optimizer.param_groups[0]['lr']
        scheduler.step(metrics['bce'])
        row = {'epoch': epoch, 'train_bce': sums['bce']/sums['targets'],
               'train_objective_weighted_by_next_targets': sums['objective']/sums['targets'],
               'validation': metrics, 'lr_used': lr_used, 'next_lr': optimizer.param_groups[0]['lr'],
               'batch_generator_state_sha256': batch_order_sha, 'seconds': time.perf_counter()-tick}
        with (run_dir/'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        if metrics['auc'] > best_auc:
            best_auc, best, stale = metrics['auc'], row, 0
            torch.save({'model_state_dict': model.state_dict(), 'num_skills': k,
                        'hidden_size': config['hidden_size'], 'num_layers': 1, 'dropout': config['dropout'],
                        'epoch': epoch, 'metrics': metrics, 'val_loss': metrics['bce'], 'select_metric': 'auc',
                        'experiment_config': settings, 'skill_map': manifest['skill_map'],
                        'split_sha256': settings['split_sha256']}, run_dir/'dkt_weights.pt')
        else:
            stale += 1
        print(f'{variant} epoch={epoch} AUC={metrics["auc"]:.6f} BCE={metrics["bce"]:.6f} best={best_auc:.6f} seconds={row["seconds"]:.1f}', flush=True)
        if stale >= config['patience']:
            break
    # Confirma que o artefato gravado reproduz exatamente sua validação.
    checkpoint = torch.load(run_dir/'dkt_weights.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    reevaluated = evaluate_metrics(model, val_dl, device)
    if any(not math.isclose(reevaluated[key], value, rel_tol=1e-7, abs_tol=1e-8)
           for key, value in best['validation'].items()):
        raise AssertionError('Checkpoint não reproduz métricas selecionadas')
    result = {'variant': variant, 'best_epoch': best['epoch'], 'epochs_executed': epoch,
              'stopping_reason': 'patience' if stale >= config['patience'] else 'epoch_budget',
              'validation': reevaluated, 'elapsed_seconds': time.perf_counter()-started,
              'checkpoint_sha256': digest(run_dir/'dkt_weights.pt'), 'initial_state_sha256': initial_sha,
              'split_sha256': settings['split_sha256'], 'test_evaluated': False}
    write_json(run_dir/'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=Path('data/skill_builder_data_corrected.csv'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--train-seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1:
        parser.error('epochs, patience e threads devem ser positivos')
    output = args.output_dir.resolve()
    manifest, sequences = prepare(args.csv.resolve(), output, args.split_seed)
    print(json.dumps(manifest['partitions'], indent=2), flush=True)
    if args.prepare_only:
        return
    config = {'train_seed': args.train_seed, 'epochs': args.epochs, 'patience': args.patience,
              'threads': args.threads, 'batch_size': 32, 'hidden_size': 200, 'dropout': .5,
              'lr': .001, 'weight_decay': .00001, 'grad_clip': 1.0}
    # Plano registrado antes de qualquer resultado; teste não é passado ao treino.
    protocol = {'config': config, 'split_sha256': digest(output/'split.json'),
                'variants': {'bce': [0.,0.,0.], 'dkt_plus': [.1,.003,3.]},
                'only_changed_factor': 'reconstruction and waviness regularizers', 'test_evaluated': False}
    if (output/'protocol.json').exists():
        raise FileExistsError('Experimento existente: use uma nova pasta para evitar sobrescrita')
    write_json(output/'protocol.json', protocol)
    training_sequences = {k: sequences[k] for k in ('train', 'validation')}
    results = [run_variant(output, manifest, training_sequences, config, v) for v in protocol['variants']]
    assert results[0]['initial_state_sha256'] == results[1]['initial_state_sha256']
    histories = [[json.loads(line) for line in (output/v/'history.jsonl').read_text().splitlines()]
                 for v in protocol['variants']]
    assert all(a['batch_generator_state_sha256']==b['batch_generator_state_sha256'] for a,b in zip(*histories))
    write_json(output/'comparison.json', {'results': results,
               'delta_validation_auc_plus_minus_bce': results[1]['validation']['auc']-results[0]['validation']['auc'],
               'paired_initialization_and_batch_order_verified': True, 'test_evaluated': False,
               'interpretation': 'one paired training seed; exploratory validation comparison, not independent test evidence'})


if __name__ == '__main__':
    main()
