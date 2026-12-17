"""Offline-safe CLI scaffolding; --help never imports scientific backends."""
import argparse

def scaffold_main(operation):
    parser = argparse.ArgumentParser(description=f'Phase 3 {operation}: architecture scaffold, not implemented')
    parser.add_argument('--config', required=True, help='repository Phase 3 YAML configuration')
    parser.add_argument('--split', choices=('train', 'val'), default='val')
    parser.add_argument('--registry', help='local ignored artifact registry')
    parser.add_argument('--output', required=True, help='fresh outputs/phase3/<owner>/<run_id> directory')
    parser.parse_args()
    raise NotImplementedError(f'Phase 3 {operation} is pending member implementation; no data was accessed')
