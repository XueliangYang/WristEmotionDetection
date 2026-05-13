import os
import sys
import glob
import pandas as pd


def merge_labeled(participants_dir: str, pattern: str, output_path: str) -> int:
    parts = []
    folders = sorted(glob.glob(os.path.join(participants_dir, pattern)))
    for f in folders:
        if not os.path.isdir(f):
            continue
        pid = os.path.basename(f).split('#')[1]
        labeled = os.path.join(f, f'P{pid}_Prepared_withDatetime_v7_labeled.csv')
        if os.path.exists(labeled):
            df = pd.read_csv(labeled)
            # Ensure Participant exists; otherwise fill from the folder id.
            if 'Participant' not in df.columns:
                df.insert(0, 'Participant', int(pid))
            parts.append(df)
    if not parts:
        print("No labeled files found")
        return 0
    merged = pd.concat(parts, axis=0, ignore_index=True)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"Merged {len(parts)} participants into {output_path} ({len(merged)} rows)")
    return len(parts)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--participants_dir', type=str, default='ParticipantData/Brooklyn/ParticipantData')
    parser.add_argument('--pattern', type=str, default='Participant#*')
    parser.add_argument('--output', type=str, default='ParticipantData/Brooklyn/merged_v7_v2_labeled.csv')
    args = parser.parse_args()
    merge_labeled(args.participants_dir, args.pattern, args.output)


if __name__ == '__main__':
    main()
