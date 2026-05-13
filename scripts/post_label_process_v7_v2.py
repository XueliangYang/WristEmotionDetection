import os
import sys
import glob
import pandas as pd


def add_predictions_to_withdatetime(folder: str) -> bool:
    try:
        participant_id = os.path.basename(folder).split('#')[1]
        pred_path = os.path.join(folder, f'P{participant_id}_predictions_v7.csv')
        withdt_path = os.path.join(folder, f'P{participant_id}_Prepared_withDatetime_v7.csv')
        if not (os.path.exists(pred_path) and os.path.exists(withdt_path)):
            print(f"Missing required files in {folder}")
            return False
        pred_df = pd.read_csv(pred_path)
        dt_df = pd.read_csv(withdt_path)
        if len(pred_df) != len(dt_df):
            print(f"Row count mismatch in {folder}: pred={len(pred_df)} vs dt={len(dt_df)}; aligning by index")
        n = min(len(pred_df), len(dt_df))
        dt_df = dt_df.iloc[:n].copy()
        pred_df = pred_df.iloc[:n].copy()
        # build reduced, user-facing table: Participant, Date, Time, 6 raw channels, Predicted_L, Emotional_State, DateTime
        if 'DateTime' in dt_df.columns:
            dt_series = dt_df['DateTime'].astype(str)
            date_col = dt_series.str.slice(0, 10)
            time_col = dt_series.str.slice(11).str.split('.').str[0]
        else:
            # fallback: synthesize empty values
            dt_series = pd.Series([''] * n)
            date_col = pd.Series([''] * n)
            time_col = pd.Series([''] * n)

        if 'emotional_state' in pred_df.columns:
            emo = pred_df['emotional_state']
        else:
            label_map = {0: 'Baseline', 1: 'Stress', 2: 'Amusement/Meditation'}
            emo = pred_df['predicted_label'].map(label_map)

        # Some prepared files include subject; otherwise fill from participant_id.
        if 'subject' in dt_df.columns:
            participant_series = dt_df['subject']
        else:
            participant_series = pd.Series([int(participant_id)] * n)

        out_reduced = pd.DataFrame({
            'Participant': participant_series.astype(int),
            'Date': date_col,
            'Time': time_col,
            'acc-x': dt_df.get('ACC_x', pd.Series([None]*n)),
            'acc-y': dt_df.get('ACC_y', pd.Series([None]*n)),
            'acc-z': dt_df.get('ACC_z', pd.Series([None]*n)),
            'BVP': dt_df.get('BVP', pd.Series([None]*n)),
            'EDA': dt_df.get('EDA', pd.Series([None]*n)),
            'Temp': dt_df.get('TEMP', pd.Series([None]*n)),
            'Predicted_L': pred_df['predicted_label'].values,
            'Emotional_State': emo.values,
            'DateTime': dt_series,
        })

        out_path = os.path.join(folder, f'P{participant_id}_Prepared_withDatetime_v7_labeled.csv')
        out_reduced.to_csv(out_path, index=False)
        print(f"Created {out_path} (reduced columns)")
        return True
    except Exception as e:
        print(f"Error merging predictions for {folder}: {str(e)}")
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--participants_dir', type=str, default='ParticipantData/Brooklyn/ParticipantData')
    parser.add_argument('--pattern', type=str, default='Participant#*')
    args = parser.parse_args()

    folders = sorted(glob.glob(os.path.join(args.participants_dir, args.pattern)))
    ok = 0
    for f in folders:
        if os.path.isdir(f):
            ok += 1 if add_predictions_to_withdatetime(f) else 0
    print(f"Labeled {ok}/{len(folders)} participants")


if __name__ == '__main__':
    main()
