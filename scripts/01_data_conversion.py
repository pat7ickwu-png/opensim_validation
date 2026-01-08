"""
Data Conversion Script
Converts LPMS-IG1 IMU data to OpenSim format (.sto files)
Task #1 Implementation
"""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from pathlib import Path
import json


class LPMSDataConverter:
    """
    Convert LPMS-IG1 CAN bus data to OpenSim format
    """

    def __init__(self, config_path=None):
        """
        Initialize converter with calibration parameters

        Args:
            config_path: Path to calibration JSON file
        """
        self.config = self._load_config(config_path)
        self.imu_names = ['pelvis', 'thigh_l', 'thigh_r']

    def _load_config(self, config_path):
        """Load IMU placement calibration"""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        else:
            # Default calibration (identity - update after Task #2)
            return {
                'pelvis': {
                    'rotation': np.eye(3).tolist(),
                    'offset': [0, 0, 0]
                },
                'thigh_l': {
                    'rotation': np.eye(3).tolist(),
                    'offset': [0, 0, 0]
                },
                'thigh_r': {
                    'rotation': np.eye(3).tolist(),
                    'offset': [0, 0, 0]
                }
            }

    def load_lpms_csv(self, csv_path, imu_id):
        """
        Load raw LPMS-IG1 CSV data

        Args:
            csv_path: Path to CSV file from CAN bus logger
            imu_id: 0=pelvis, 1=thigh_l, 2=thigh_r

        Returns:
            DataFrame with columns: time, quat_w, quat_x, quat_y, quat_z,
                                   gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z
        """
        # Expected CSV format from LPMS-IG1 CAN parser:
        # timestamp,can_id,dlc,data[0-7]

        df = pd.read_csv(csv_path)

        # Filter by IMU CAN ID (example: 0x100 + imu_id)
        imu_can_id = 0x100 + imu_id
        df_imu = df[df['can_id'] == imu_can_id].copy()

        # Parse CAN data payload to IMU measurements
        # This depends on LPMS-IG1 CAN protocol
        parsed_data = self._parse_can_frames(df_imu)

        return parsed_data

    def _parse_can_frames(self, df_can):
        """
        Parse LPMS-IG1 CAN frames to sensor data

        LPMS-IG1 sends data in multiple frames:
        - Frame 0: Quaternion w, x (16-bit each)
        - Frame 1: Quaternion y, z
        - Frame 2: Gyro x, y, z (16-bit each, scaled)
        - Frame 3: Acc x, y, z
        """
        data = {
            'time': [],
            'quat_w': [], 'quat_x': [], 'quat_y': [], 'quat_z': [],
            'gyro_x': [], 'gyro_y': [], 'gyro_z': [],
            'acc_x': [], 'acc_y': [], 'acc_z': []
        }

        # Group frames by timestamp (assuming burst transmission)
        frame_groups = df_can.groupby('timestamp')

        for timestamp, group in frame_groups:
            # Extract frames
            frames = {}
            for _, row in group.iterrows():
                frame_type = row['data[0]']  # First byte indicates frame type
                frames[frame_type] = row

            # Parse quaternion (assuming frame types 0x01, 0x02)
            if 0x01 in frames and 0x02 in frames:
                quat_w = self._bytes_to_float(frames[0x01], offset=1, scale=1.0)
                quat_x = self._bytes_to_float(frames[0x01], offset=3, scale=1.0)
                quat_y = self._bytes_to_float(frames[0x02], offset=1, scale=1.0)
                quat_z = self._bytes_to_float(frames[0x02], offset=3, scale=1.0)

                # Normalize quaternion
                norm = np.sqrt(quat_w**2 + quat_x**2 + quat_y**2 + quat_z**2)
                quat_w /= norm
                quat_x /= norm
                quat_y /= norm
                quat_z /= norm
            else:
                continue  # Skip incomplete frame groups

            # Parse gyro (frame 0x03)
            if 0x03 in frames:
                gyro_x = self._bytes_to_float(frames[0x03], offset=1, scale=0.0174533)  # deg/s to rad/s
                gyro_y = self._bytes_to_float(frames[0x03], offset=3, scale=0.0174533)
                gyro_z = self._bytes_to_float(frames[0x03], offset=5, scale=0.0174533)
            else:
                gyro_x = gyro_y = gyro_z = 0.0

            # Parse accelerometer (frame 0x04)
            if 0x04 in frames:
                acc_x = self._bytes_to_float(frames[0x04], offset=1, scale=9.81)  # g to m/s²
                acc_y = self._bytes_to_float(frames[0x04], offset=3, scale=9.81)
                acc_z = self._bytes_to_float(frames[0x04], offset=5, scale=9.81)
            else:
                acc_x = acc_y = acc_z = 0.0

            # Append to data
            data['time'].append(timestamp)
            data['quat_w'].append(quat_w)
            data['quat_x'].append(quat_x)
            data['quat_y'].append(quat_y)
            data['quat_z'].append(quat_z)
            data['gyro_x'].append(gyro_x)
            data['gyro_y'].append(gyro_y)
            data['gyro_z'].append(gyro_z)
            data['acc_x'].append(acc_x)
            data['acc_y'].append(acc_y)
            data['acc_z'].append(acc_z)

        return pd.DataFrame(data)

    def _bytes_to_float(self, row, offset, scale):
        """Convert 2 bytes to signed int16 and scale"""
        low_byte = row[f'data[{offset}]']
        high_byte = row[f'data[{offset+1}]']
        value = np.int16((high_byte << 8) | low_byte)
        return value * scale / 32768.0  # Assuming 16-bit signed range

    def apply_calibration(self, quat, imu_name):
        """
        Apply coordinate transform calibration (Task #2)

        Args:
            quat: [w, x, y, z] quaternion from IMU
            imu_name: 'pelvis', 'thigh_l', 'thigh_r'

        Returns:
            Quaternion in OpenSim body frame
        """
        # Get calibration rotation matrix
        R_calib = np.array(self.config[imu_name]['rotation'])

        # Convert quaternion to rotation matrix
        R_imu = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()  # [x,y,z,w]

        # Apply calibration: R_opensim = R_calib @ R_imu
        R_opensim = R_calib @ R_imu

        # Convert back to quaternion
        quat_opensim = Rotation.from_matrix(R_opensim).as_quat()  # Returns [x,y,z,w]

        # Return as [w,x,y,z]
        return [quat_opensim[3], quat_opensim[0], quat_opensim[1], quat_opensim[2]]

    def to_opensim_sto(self, imu_data_dict, output_path):
        """
        Export to OpenSim .sto format for IMU orientations

        Args:
            imu_data_dict: {'pelvis': df, 'thigh_l': df, 'thigh_r': df}
            output_path: Path to output .sto file
        """
        # Align all IMU data to common time base
        time_common = imu_data_dict['pelvis']['time'].values

        # Build data matrix
        data_matrix = [time_common]
        column_labels = ['time']

        for imu_name in self.imu_names:
            df = imu_data_dict[imu_name]

            # Interpolate to common time base if needed
            if not np.array_equal(df['time'].values, time_common):
                df = self._interpolate_to_time(df, time_common)

            # Apply calibration
            for idx in range(len(df)):
                quat_raw = [df.iloc[idx]['quat_w'], df.iloc[idx]['quat_x'],
                           df.iloc[idx]['quat_y'], df.iloc[idx]['quat_z']]
                quat_calib = self.apply_calibration(quat_raw, imu_name)
                df.loc[idx, 'quat_w_calib'] = quat_calib[0]
                df.loc[idx, 'quat_x_calib'] = quat_calib[1]
                df.loc[idx, 'quat_y_calib'] = quat_calib[2]
                df.loc[idx, 'quat_z_calib'] = quat_calib[3]

            # Add to data matrix
            data_matrix.append(df['quat_w_calib'].values)
            data_matrix.append(df['quat_x_calib'].values)
            data_matrix.append(df['quat_y_calib'].values)
            data_matrix.append(df['quat_z_calib'].values)

            column_labels.extend([
                f'{imu_name}_imu_qw',
                f'{imu_name}_imu_qx',
                f'{imu_name}_imu_qy',
                f'{imu_name}_imu_qz'
            ])

        # Write .sto file
        data_array = np.column_stack(data_matrix)

        with open(output_path, 'w') as f:
            # Header
            f.write("OpenSim Orientation File\n")
            f.write("version=1\n")
            f.write(f"nRows={len(time_common)}\n")
            f.write(f"nColumns={len(column_labels)}\n")
            f.write("inDegrees=no\n")
            f.write("\n")
            f.write("endheader\n")

            # Column labels
            f.write('\t'.join(column_labels) + '\n')

            # Data
            for row in data_array:
                f.write('\t'.join([f'{val:.6f}' for val in row]) + '\n')

        print(f"Saved OpenSim orientation file: {output_path}")

    def _interpolate_to_time(self, df, time_target):
        """Interpolate DataFrame to target time vector"""
        df_interp = pd.DataFrame({'time': time_target})

        for col in df.columns:
            if col != 'time':
                df_interp[col] = np.interp(time_target, df['time'], df[col])

        return df_interp


def main():
    """Example usage"""

    # Initialize converter
    converter = LPMSDataConverter(config_path='../calibration/imu_calibration.json')

    # Load raw data for each IMU
    subject_id = 'subject01'
    trial_id = 'trial01_walking'

    imu_data = {}
    for imu_id, imu_name in enumerate(['pelvis', 'thigh_l', 'thigh_r']):
        csv_path = f'../data/raw/{subject_id}/{trial_id}_imu_{imu_id}.csv'
        imu_data[imu_name] = converter.load_lpms_csv(csv_path, imu_id)
        print(f"Loaded {imu_name}: {len(imu_data[imu_name])} samples")

    # Convert to OpenSim format
    output_path = f'../data/processed/{subject_id}/{trial_id}_orientations.sto'
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    converter.to_opensim_sto(imu_data, output_path)


if __name__ == '__main__':
    main()
