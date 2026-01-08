"""
OpenSim Inverse Dynamics Wrapper
Runs ID with and without GRF (Tasks #4-5)
"""

import opensim as osim
import numpy as np
import time
from pathlib import Path


class OpenSimID:
    """
    Wrapper for OpenSim Inverse Dynamics
    """

    def __init__(self, model_path):
        """
        Args:
            model_path: Path to OpenSim model (.osim)
        """
        self.model_path = model_path
        self.model = osim.Model(model_path)

    def run_id_with_grf(self, kinematics_file, grf_xml_path, output_file):
        """
        Run inverse dynamics WITH force plate data (Task #4)

        Args:
            kinematics_file: Path to IK results (.mot)
            grf_xml_path: Path to external loads XML file
            output_file: Path for output moments (.sto)

        Returns:
            moments: TimeSeriesTable
            time_per_frame: Computation time (ms per frame)
        """
        print(f"\nRunning ID WITH GRF (Task #4)...")
        print(f"  Kinematics: {kinematics_file}")
        print(f"  GRF: {grf_xml_path}")

        # Create ID tool
        id_tool = osim.InverseDynamicsTool()

        # Set model
        id_tool.setModel(self.model)

        # Set kinematics
        id_tool.setCoordinatesFileName(kinematics_file)

        # Set external loads (GRF)
        id_tool.setExternalLoadsFileName(grf_xml_path)

        # Set output
        id_tool.setOutputGenForceFileName(output_file)

        # Measure computation time (Task #4 metric)
        start_time = time.time()
        success = id_tool.run()
        elapsed = time.time() - start_time

        if not success:
            print("  ❌ ID failed")
            return None, None

        # Load results
        moments = osim.TimeSeriesTable(output_file)
        num_frames = moments.getNumRows()
        time_per_frame = (elapsed / num_frames) * 1000  # ms

        print(f"  ✅ ID completed in {elapsed:.2f}s")
        print(f"  ⏱️  Time per frame: {time_per_frame:.2f} ms")
        print(f"  {'✅' if time_per_frame < 5 else '❌'} Real-time capable: {time_per_frame < 5} (target: <5ms)")

        return moments, time_per_frame

    def run_id_without_grf(self, kinematics_file, output_file):
        """
        Run inverse dynamics WITHOUT force plate data (Task #5)
        Uses quasi-static assumption

        Args:
            kinematics_file: Path to IK results (.mot)
            output_file: Path for output moments (.sto)

        Returns:
            moments: TimeSeriesTable
        """
        print(f"\nRunning ID WITHOUT GRF (Task #5)...")
        print(f"  Kinematics: {kinematics_file}")
        print(f"  Method: Quasi-static assumption")

        # Create ID tool
        id_tool = osim.InverseDynamicsTool()

        # Set model
        id_tool.setModel(self.model)

        # Set kinematics
        id_tool.setCoordinatesFileName(kinematics_file)

        # NO external loads (this is the key difference!)
        # OpenSim will use quasi-static assumptions

        # Set output
        id_tool.setOutputGenForceFileName(output_file)

        # Run
        start_time = time.time()
        success = id_tool.run()
        elapsed = time.time() - start_time

        if not success:
            print("  ❌ ID without GRF failed")
            return None

        # Load results
        moments = osim.TimeSeriesTable(output_file)

        print(f"  ✅ ID completed in {elapsed:.2f}s")

        return moments

    def extract_hip_moments(self, moments_table, body_mass=70.0):
        """
        Extract and normalize hip moments

        Args:
            moments_table: OpenSim TimeSeriesTable
            body_mass: Body mass in kg for normalization

        Returns:
            Dictionary with time and normalized moments
        """
        time = np.array(moments_table.getIndependentColumn())

        # Extract hip flexion moments (Nm)
        hip_flexion_l = moments_table.getDependentColumn('hip_flexion_l_moment').to_numpy()
        hip_flexion_r = moments_table.getDependentColumn('hip_flexion_r_moment').to_numpy()

        # Normalize by body mass
        hip_flexion_l_norm = hip_flexion_l / body_mass
        hip_flexion_r_norm = hip_flexion_r / body_mass

        return {
            'time': time,
            'hip_moment_l': hip_flexion_l_norm,
            'hip_moment_r': hip_flexion_r_norm,
            'body_mass': body_mass
        }

    def batch_process(self, kinematics_dir, grf_dir, output_dir, use_grf=True):
        """
        Batch process multiple trials

        Args:
            kinematics_dir: Directory with IK .mot files
            grf_dir: Directory with GRF XML files (if use_grf=True)
            output_dir: Output directory
            use_grf: Whether to use GRF data
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        mot_files = list(Path(kinematics_dir).glob('*_IK.mot'))

        print(f"\nBatch processing {len(mot_files)} trials with {'GRF' if use_grf else 'NO GRF'}...")

        results = []
        for mot_file in mot_files:
            trial_name = mot_file.stem.replace('_IK', '')

            if use_grf:
                grf_xml = Path(grf_dir) / f'{trial_name}_grf.xml'
                output_file = Path(output_dir) / f'{trial_name}_ID_with_grf.sto'

                moments, time_per_frame = self.run_id_with_grf(
                    str(mot_file), str(grf_xml), str(output_file)
                )

                results.append({
                    'trial': trial_name,
                    'success': moments is not None,
                    'time_per_frame': time_per_frame,
                    'output': str(output_file) if moments is not None else None
                })
            else:
                output_file = Path(output_dir) / f'{trial_name}_ID_no_grf.sto'

                moments = self.run_id_without_grf(str(mot_file), str(output_file))

                results.append({
                    'trial': trial_name,
                    'success': moments is not None,
                    'output': str(output_file) if moments is not None else None
                })

        success_count = sum([r['success'] for r in results])
        print(f"\n✅ Batch ID complete: {success_count}/{len(mot_files)} successful")

        return results


def main():
    """Example usage"""

    # Initialize ID
    id_tool = OpenSimID(model_path='../models/rajagopal_imu.osim')

    subject_id = 'subject01'
    trial_id = 'trial01_walking'

    kinematics_file = f'../data/processed/{subject_id}/{trial_id}_IK.mot'

    # Task #4: ID with GRF
    grf_xml = f'../setup/external_loads_right.xml'
    output_with_grf = f'../results/{subject_id}/{trial_id}_ID_with_grf.sto'

    moments_with_grf, time_per_frame = id_tool.run_id_with_grf(
        kinematics_file, grf_xml, output_with_grf
    )

    # Task #5: ID without GRF
    output_no_grf = f'../results/{subject_id}/{trial_id}_ID_no_grf.sto'

    moments_no_grf = id_tool.run_id_without_grf(
        kinematics_file, output_no_grf
    )

    # Extract and compare
    if moments_with_grf and moments_no_grf:
        data_with = id_tool.extract_hip_moments(moments_with_grf, body_mass=70.0)
        data_no = id_tool.extract_hip_moments(moments_no_grf, body_mass=70.0)

        print(f"\nHip moment range:")
        print(f"  With GRF:    {np.min(data_with['hip_moment_l']):.3f} to {np.max(data_with['hip_moment_l']):.3f} Nm/kg")
        print(f"  Without GRF: {np.min(data_no['hip_moment_l']):.3f} to {np.max(data_no['hip_moment_l']):.3f} Nm/kg")


if __name__ == '__main__':
    main()
