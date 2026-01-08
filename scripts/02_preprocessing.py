"""
Preprocessing and Synchronization Script
Handles filtering, synchronization, and gait event detection
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


class DataPreprocessor:
    """
    Preprocess IMU and force plate data
    """

    def __init__(self, imu_fs=200, grf_fs=1000):
        """
        Args:
            imu_fs: IMU sampling frequency (Hz)
            grf_fs: Force plate sampling frequency (Hz)
        """
        self.imu_fs = imu_fs
        self.grf_fs = grf_fs

    def load_force_plate_data(self, csv_path):
        """
        Load force plate data

        Expected columns: time, fx, fy, fz, mx, my, mz, cop_x, cop_y, cop_z
        """
        df = pd.read_csv(csv_path)
        return df

    def synchronize_streams(self, imu_data, grf_data, method='cross_correlation'):
        """
        Synchronize IMU and force plate data

        Args:
            imu_data: DataFrame with IMU data (must have 'time' and 'acc_z')
            grf_data: DataFrame with GRF data (must have 'time' and 'fz')
            method: 'cross_correlation' or 'manual_trigger'

        Returns:
            time_offset: Offset to add to IMU time to align with GRF
        """
        if method == 'cross_correlation':
            return self._sync_cross_correlation(imu_data, grf_data)
        elif method == 'manual_trigger':
            return self._sync_manual_trigger(imu_data, grf_data)
        else:
            raise ValueError(f"Unknown synchronization method: {method}")

    def _sync_cross_correlation(self, imu_data, grf_data):
        """
        Synchronize using cross-correlation of characteristic signals
        """
        # Resample both to common frequency
        fs_common = min(self.imu_fs, self.grf_fs)

        # Extract vertical acceleration and GRF
        imu_acc_z = imu_data['acc_z'].values
        grf_fz = grf_data['fz'].values

        # Normalize
        imu_norm = (imu_acc_z - np.mean(imu_acc_z)) / np.std(imu_acc_z)
        grf_norm = (grf_fz - np.mean(grf_fz)) / np.std(grf_fz)

        # Cross-correlate
        correlation = signal.correlate(grf_norm, imu_norm, mode='full')
        lags = signal.correlation_lags(len(grf_norm), len(imu_norm), mode='full')

        # Find peak correlation
        peak_idx = np.argmax(correlation)
        lag_samples = lags[peak_idx]

        # Convert to time offset
        time_offset = lag_samples / fs_common

        print(f"Synchronization: lag = {lag_samples} samples ({time_offset:.3f} s)")
        print(f"Correlation coefficient: {correlation[peak_idx] / len(imu_norm):.3f}")

        # Plot for verification
        self._plot_sync_verification(imu_data, grf_data, time_offset)

        return time_offset

    def _sync_manual_trigger(self, imu_data, grf_data):
        """
        Synchronize using manual trigger event (e.g., heel strike)
        """
        # Find first heel strike in both signals
        hs_imu_time = self._find_first_peak(imu_data['acc_z'].values, imu_data['time'].values)
        hs_grf_time = self._find_first_peak(grf_data['fz'].values, grf_data['time'].values)

        time_offset = hs_grf_time - hs_imu_time

        print(f"Manual sync: IMU HS @ {hs_imu_time:.3f}s, GRF HS @ {hs_grf_time:.3f}s")
        print(f"Offset: {time_offset:.3f}s")

        return time_offset

    def _find_first_peak(self, signal_data, time_data, threshold_factor=0.5):
        """Find first significant peak in signal"""
        threshold = threshold_factor * np.max(signal_data)
        peaks, _ = signal.find_peaks(signal_data, height=threshold)

        if len(peaks) > 0:
            return time_data[peaks[0]]
        else:
            return time_data[0]

    def _plot_sync_verification(self, imu_data, grf_data, time_offset):
        """Plot synchronized signals for visual verification"""
        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

        # Apply offset to IMU
        imu_time_sync = imu_data['time'].values + time_offset

        # Plot
        ax[0].plot(imu_time_sync, imu_data['acc_z'], label='IMU Acc Z (synced)')
        ax[0].set_ylabel('Acceleration (m/s²)')
        ax[0].legend()
        ax[0].grid(True)

        ax[1].plot(grf_data['time'], grf_data['fz'], label='GRF Z', color='orange')
        ax[1].set_xlabel('Time (s)')
        ax[1].set_ylabel('Force (N)')
        ax[1].legend()
        ax[1].grid(True)

        plt.tight_layout()
        plt.savefig('../results/sync_verification.png', dpi=150)
        plt.close()

    def apply_sync_offset(self, imu_data_dict, offset):
        """
        Apply time offset to all IMU dataframes

        Args:
            imu_data_dict: {'pelvis': df, 'thigh_l': df, 'thigh_r': df}
            offset: Time offset (seconds)

        Returns:
            Synchronized data dictionary
        """
        synced_data = {}
        for imu_name, df in imu_data_dict.items():
            df_sync = df.copy()
            df_sync['time'] = df_sync['time'] + offset
            synced_data[imu_name] = df_sync

        return synced_data

    def filter_imu_data(self, imu_data, cutoff_hz=15, order=4):
        """
        Low-pass filter IMU signals

        Args:
            imu_data: DataFrame with IMU data
            cutoff_hz: Filter cutoff frequency
            order: Butterworth filter order

        Returns:
            Filtered DataFrame
        """
        df_filtered = imu_data.copy()

        # Design filter
        sos = signal.butter(order, cutoff_hz, btype='low', fs=self.imu_fs, output='sos')

        # Filter gyro and acceleration
        filter_cols = ['gyro_x', 'gyro_y', 'gyro_z', 'acc_x', 'acc_y', 'acc_z']

        for col in filter_cols:
            if col in df_filtered.columns:
                df_filtered[col] = signal.sosfiltfilt(sos, df_filtered[col])

        return df_filtered

    def detect_gait_events(self, grf_data, threshold=20):
        """
        Detect heel strikes and toe-offs from force plate

        Args:
            grf_data: DataFrame with 'time' and 'fz' columns
            threshold: Force threshold in Newtons

        Returns:
            Dictionary with heel_strikes and toe_offs arrays (timestamps)
        """
        fz = grf_data['fz'].values
        time = grf_data['time'].values

        # Heel strike: force rises above threshold
        heel_strikes = []
        for i in range(1, len(fz)):
            if fz[i-1] < threshold and fz[i] >= threshold:
                heel_strikes.append(time[i])

        # Toe-off: force drops below threshold
        toe_offs = []
        for i in range(1, len(fz)):
            if fz[i-1] >= threshold and fz[i] < threshold:
                toe_offs.append(time[i])

        events = {
            'heel_strikes': np.array(heel_strikes),
            'toe_offs': np.array(toe_offs)
        }

        print(f"Detected {len(heel_strikes)} heel strikes, {len(toe_offs)} toe-offs")

        return events

    def export_grf_to_mot(self, grf_data, output_path, side='right'):
        """
        Export force plate data to OpenSim .mot format

        Args:
            grf_data: DataFrame with GRF data
            output_path: Path to output .mot file
            side: 'left' or 'right' foot
        """
        # OpenSim expects columns:
        # time, ground_force_vx, ground_force_vy, ground_force_vz,
        # ground_force_px, ground_force_py, ground_force_pz,
        # ground_torque_x, ground_torque_y, ground_torque_z

        with open(output_path, 'w') as f:
            # Header
            f.write(f"Ground Reaction Force Data ({side})\n")
            f.write("version=1\n")
            f.write(f"nRows={len(grf_data)}\n")
            f.write("nColumns=10\n")
            f.write("inDegrees=yes\n")
            f.write("\n")
            f.write("endheader\n")

            # Column labels
            cols = [
                'time',
                f'ground_force_{side}_vx', f'ground_force_{side}_vy', f'ground_force_{side}_vz',
                f'ground_force_{side}_px', f'ground_force_{side}_py', f'ground_force_{side}_pz',
                f'ground_torque_{side}_x', f'ground_torque_{side}_y', f'ground_torque_{side}_z'
            ]
            f.write('\t'.join(cols) + '\n')

            # Data
            for _, row in grf_data.iterrows():
                data_row = [
                    row['time'],
                    row['fx'], row['fy'], row['fz'],
                    row['cop_x'], row['cop_y'], row['cop_z'],
                    row['mx'], row['my'], row['mz']
                ]
                f.write('\t'.join([f'{val:.6f}' for val in data_row]) + '\n')

        print(f"Saved GRF .mot file: {output_path}")


def main():
    """Example usage"""

    # Load data
    preprocessor = DataPreprocessor(imu_fs=200, grf_fs=1000)

    subject_id = 'subject01'
    trial_id = 'trial01_walking'

    # Load IMU data (from previous step)
    import sys
    sys.path.append('.')
    from data_conversion import LPMSDataConverter
    converter = LPMSDataConverter()

    imu_data = {}
    for imu_id, imu_name in enumerate(['pelvis', 'thigh_l', 'thigh_r']):
        csv_path = f'../data/raw/{subject_id}/{trial_id}_imu_{imu_id}.csv'
        imu_data[imu_name] = converter.load_lpms_csv(csv_path, imu_id)

    # Load force plate data
    grf_data = preprocessor.load_force_plate_data(
        f'../data/raw/{subject_id}/{trial_id}_forceplate.csv'
    )

    # Synchronize
    time_offset = preprocessor.synchronize_streams(
        imu_data['pelvis'], grf_data, method='cross_correlation'
    )

    # Apply offset
    imu_data_synced = preprocessor.apply_sync_offset(imu_data, time_offset)

    # Filter
    for imu_name in imu_data_synced:
        imu_data_synced[imu_name] = preprocessor.filter_imu_data(imu_data_synced[imu_name])

    # Detect gait events
    events = preprocessor.detect_gait_events(grf_data)

    # Export GRF
    preprocessor.export_grf_to_mot(
        grf_data,
        f'../data/processed/{subject_id}/{trial_id}_grf_right.mot',
        side='right'
    )

    # Save synchronized IMU data
    converter.to_opensim_sto(
        imu_data_synced,
        f'../data/processed/{subject_id}/{trial_id}_orientations_synced.sto'
    )


if __name__ == '__main__':
    main()
