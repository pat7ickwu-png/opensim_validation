# OpenSim Validation Pipeline

Complete validation pipeline for IMU-based inverse dynamics using OpenSim as ground truth.

**Project**: Cataclysm Core Hip Exoskeleton
**Purpose**: Validate real-time inverse dynamics algorithms (Tasks #1-7)

---

## Overview

This pipeline validates IMU-based inverse dynamics by comparing against OpenSim ground truth with force plate data.

### Tasks Covered

1. **Task #1**: Convert LPMS-IG1 IMU data to OpenSim format
2. **Task #2**: IMU placement calibration and synchronization
3. **Task #3**: Inverse Kinematics from IMU orientations
4. **Task #4**: Inverse Dynamics WITH GRF (real-time validation, target <5ms/frame)
5. **Task #5**: Inverse Dynamics WITHOUT GRF (error analysis, target RMSE <0.30 Nm/kg)
6. **Task #6**: Validate pipeline with real LPMS-IG1 hardware data
7. **Task #7**: Compare TCN algorithm predictions with OpenSim ground truth

---

## Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify OpenSim installation
python -c "import opensim; print(opensim.__version__)"
```

### 2. Setup Data Structure

```
opensim_validation/
├── data/
│   ├── raw/
│   │   └── subject01/
│   │       ├── trial01_walking_imu_0.csv      # Pelvis IMU
│   │       ├── trial01_walking_imu_1.csv      # Left thigh IMU
│   │       ├── trial01_walking_imu_2.csv      # Right thigh IMU
│   │       └── trial01_walking_forceplate.csv # GRF data
│   └── processed/  # Auto-generated
├── models/
│   └── rajagopal_imu.osim  # OpenSim model (download separately)
├── config/
│   ├── pipeline_config.json
│   └── subjects.json
└── results/  # Auto-generated
```

### 3. Download OpenSim Model

Download the Rajagopal 2016 model with IMU support:

```bash
# Download from OpenSim website or SimTK
# Place in models/rajagopal_imu.osim
```

Or use the standard Rajagopal model and add IMU sensors manually.

### 4. Run Single Subject Validation

```bash
cd scripts

# Run complete pipeline for one subject
python main_pipeline.py --subject subject01 --trial trial01_walking --mass 70.0
```

### 5. Run Batch Processing

```bash
# Process all subjects defined in subjects.json
python main_pipeline.py --batch --subjects-config ../config/subjects.json
```

---

## Usage Examples

### Individual Module Usage

#### Data Conversion (Task #1)
```python
from data_conversion import LPMSDataConverter

converter = LPMSDataConverter(config_path='../calibration/imu_calibration.json')

imu_data = {}
for imu_id, imu_name in enumerate(['pelvis', 'thigh_l', 'thigh_r']):
    csv_path = f'../data/raw/subject01/trial01_imu_{imu_id}.csv'
    imu_data[imu_name] = converter.load_lpms_csv(csv_path, imu_id)

converter.to_opensim_sto(imu_data, '../data/processed/subject01/orientations.sto')
```

#### Preprocessing & Synchronization (Task #2)
```python
from preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(imu_fs=200, grf_fs=1000)

# Synchronize IMU and GRF
time_offset = preprocessor.synchronize_streams(
    imu_data['pelvis'],
    grf_data,
    method='cross_correlation'
)

# Apply filtering
imu_data_filtered = preprocessor.filter_imu_data(imu_data['pelvis'], cutoff_hz=15)
```

#### Inverse Kinematics (Task #3)
```python
from opensim_ik import OpenSimIK

ik = OpenSimIK(model_path='../models/rajagopal_imu.osim')
motion = ik.run_ik(
    orientation_file='../data/processed/subject01/orientations.sto',
    output_motion_file='../data/processed/subject01/IK.mot'
)
```

#### Inverse Dynamics (Tasks #4-5)
```python
from opensim_id import OpenSimID

id_tool = OpenSimID(model_path='../models/rajagopal_imu.osim')

# Task #4: With GRF
moments_with_grf, time_per_frame = id_tool.run_id_with_grf(
    kinematics_file='../data/processed/subject01/IK.mot',
    grf_xml_path='../setup/external_loads_right.xml',
    output_file='../results/subject01/ID_with_grf.sto'
)

# Task #5: Without GRF
moments_no_grf = id_tool.run_id_without_grf(
    kinematics_file='../data/processed/subject01/IK.mot',
    output_file='../results/subject01/ID_no_grf.sto'
)
```

#### Error Analysis (Task #5 & #7)
```python
from error_analysis import ErrorAnalyzer

analyzer = ErrorAnalyzer()

# Task #5: Compare ID methods
task5_results = analyzer.compare_id_methods(
    moments_with_grf=data_with_grf,
    moments_no_grf=data_no_grf,
    body_mass=70.0
)

# Task #7: Validate TCN
task7_results = analyzer.compare_tcn_with_opensim(
    opensim_moments=data_with_grf,
    tcn_predictions=tcn_data,
    body_mass=70.0
)
```

---

## Configuration

### Pipeline Configuration (`config/pipeline_config.json`)

```json
{
  "opensim_model": "models/rajagopal_imu.osim",
  "imu_sampling_rate": 200,
  "grf_sampling_rate": 1000,
  "filter_cutoff": 15,

  "qc_thresholds": {
    "quaternion_norm_tolerance": 0.01,
    "max_acc_magnitude": 50,
    "max_gyro_magnitude": 10
  },

  "task5_thresholds": {
    "pass_rmse": 0.30,
    "marginal_rmse": 0.50
  }
}
```

### IMU Calibration (`calibration/imu_calibration.json`)

Default file contains identity transforms. Update after Task #2 calibration:

```json
{
  "pelvis": {
    "rotation": [[1,0,0], [0,1,0], [0,0,1]],
    "offset": [0, 0, 0]
  },
  "thigh_l": { ... },
  "thigh_r": { ... }
}
```

### Subjects Configuration (`config/subjects.json`)

```json
{
  "subjects": [
    {
      "subject_id": "subject01",
      "body_mass": 70.0,
      "height": 1.75,
      "trials": [
        {
          "trial_id": "trial01_walking",
          "activity": "walking",
          "speed": 1.2
        }
      ]
    }
  ]
}
```

---

## Output

### Automatic Report Generation

The pipeline automatically generates:

1. **PDF Report** (`reports/subject01_trial01_validation_report.pdf`)
   - Task #4: Real-time performance
   - Task #5: Error analysis with Bland-Altman plots
   - Task #7: TCN validation
   - Quality control summary

2. **Excel Results** (`reports/subject01_trial01_results.xlsx`)
   - Tabulated metrics for all tasks
   - Easy import into other analysis tools

3. **Quality Control Report** (`results/subject01/trial01_qc_report.txt`)
   - IMU data quality checks
   - IK/ID validation
   - Pass/fail status

4. **Comparison Plots** (PNG files in `results/`)
   - Task #5: ID with/without GRF comparison
   - Task #7: TCN vs OpenSim comparison

---

## Validation Criteria

### Task #4: Real-time ID with GRF
- **Target**: < 5 ms per frame
- **Status**: ✅ PASS if achieved, ❌ FAIL otherwise

### Task #5: ID without GRF
- **RMSE < 0.30 Nm/kg**: ✅ PASS (excellent agreement)
- **RMSE 0.30-0.50 Nm/kg**: ⚠️ MARGINAL (acceptable for some applications)
- **RMSE > 0.50 Nm/kg**: ❌ FAIL (unacceptable error)

### Task #7: TCN Validation
- **Target**: Match paper benchmark (RMSE 0.142 Nm/kg, R² 0.84)
- **Acceptable**: Within 1.5× of paper RMSE

---

## Data Format Requirements

### IMU Data (CSV from LPMS-IG1 CAN parser)

```csv
timestamp,can_id,dlc,data[0],data[1],data[2],data[3],data[4],data[5],data[6],data[7]
0.000,0x100,8,0x01,0x3F,0x80,0x00,0x00,0x00,0x00,0x00
```

Expected CAN IDs:
- `0x100`: Pelvis IMU
- `0x101`: Left thigh IMU
- `0x102`: Right thigh IMU

### Force Plate Data (CSV)

```csv
time,fx,fy,fz,mx,my,mz,cop_x,cop_y,cop_z
0.000,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
0.001,12.3,5.6,780.2,1.2,0.8,0.3,0.05,0.12,0.0
```

---

## Troubleshooting

### OpenSim Import Errors

```bash
# Verify OpenSim installation
python -c "import opensim; print(opensim.__version__)"

# If fails, reinstall OpenSim
pip uninstall opensim-python
pip install opensim==4.4
```

### IK/ID Failures

Check:
1. Model file exists: `models/rajagopal_imu.osim`
2. IMU orientation data is valid (quaternion norms ≈ 1)
3. Time ranges match between kinematics and GRF
4. External loads XML points to correct .mot file

### QC Failures

- **Quaternion norm errors**: Check IMU data parsing
- **Sampling rate mismatch**: Verify CAN timestamp accuracy
- **Excessive accelerations**: Check for sensor mounting issues

---

## Development

### Running Tests

```bash
cd scripts
pytest tests/
```

### Adding New Metrics

Edit `error_analysis.py` to add custom error metrics to `compare_id_methods()` or `compare_tcn_with_opensim()`.

### Customizing Reports

Modify `reporting.py` methods:
- `_create_task5_page()`: Task #5 plot layout
- `_create_task7_page()`: TCN validation plots

---

## Citation

If using this pipeline in research, please cite:

```bibtex
@software{opensim_validation_pipeline,
  title = {OpenSim Validation Pipeline for IMU-based Inverse Dynamics},
  author = {Cataclysm Core Team},
  year = {2025},
  url = {https://github.com/your-repo/opensim-validation}
}
```

---

## License

MIT License - see LICENSE file for details

---

## Support

For questions or issues:
- GitHub Issues: [https://github.com/your-repo/opensim-validation/issues]
- Documentation: See `docs/OPENSIM_VALIDATION_SCRIPTS.md` in cataclysm-core project

---

## Acknowledgments

- OpenSim: https://opensim.stanford.edu/
- Rajagopal 2016 Model: https://simtk.org/projects/full_body
- LPMS-IG1 IMU: Life Performance Research
