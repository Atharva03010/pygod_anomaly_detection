# PyGOD Anomaly Detection Script

## Overview

Graph anomaly detection pipeline that loads heterogeneous graphs, validates and converts them to homogeneous format, applies PyGOD detectors, and exports anomaly scores to CSV.

---

## Features

- **Loading & Validation**: Loads HeteroData from pickle, validates structure
- **Preprocessing**: Removes incomplete node types and connected edges
- **Conversion**: Transforms HeteroData → homogeneous graph with node mapping
- **Train/Test Split**: Extracts masks and creates data splits
- **Multi-Detector**: Tries DOMINANT, Radar, AdONE, SCAN, ANOMALOUS, DONE in order
- **Metrics**: ROC AUC, F1, Average Precision, Precision@K, Recall@K
- **CSV Export**: Saves node_id, anomaly_score, is_anomaly, threshold

---

## Requirements

```bash
pip install torch torch-geometric pygod numpy
```

See: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

---

## Usage

```bash
python pygod_detector1.py
```

**Input**: `GRAPH_HASHTAG_SMALL.pickle` (HeteroData object)

**Output**: `anomaly_scores_{DetectorName}_{YYYYMMDD_HHMMSS}.csv`

To use a different pickle file:
```python
with open('YOUR_FILE.pickle', 'rb') as f:
    graph_data = pickle.load(f)
```

---

## Output Format

### CSV Columns

| Column | Description |
|--------|-------------|
| `node_id` | Node index (0 to num_nodes-1) |
| `anomaly_score` | Higher = more anomalous |
| `is_anomaly` | 1 = anomaly, 0 = normal |
| `threshold` | Detector's decision threshold |

### Console Sections

1. Pickle loading & inspection
2. Data validation  
3. Data preprocessing & conversion
4. Train/test split
5. Anomaly detection execution
6. Performance metrics
7. CSV export

---

## Workflow

```
Load Pickle → Validate → Remove Incomplete Types → Convert to Homogeneous 
→ Create Splits → Run Detector → Compute Metrics → Export CSV
```

---

## Example Output

```
NODE INFORMATION:
Node type: user (150 nodes, 256 features)
Node type: tweet (500 nodes, 256 features)

EDGE INFORMATION:
Edge type: ('user', 'posts', 'tweet') → 1200 edges

Attempting to use detector: DOMINANT
✓ Training completed
  Training scores: min=0.0234, max=0.9876, mean=0.4523
  Anomalies detected: 65

METRICS:
  ROC AUC: 1.0000
  F1 Score: 1.0000
  Precision@10: 1.0000

✓ Anomaly scores saved to: anomaly_scores_DOMINANT_20251213_143022.csv
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| FileNotFoundError | Ensure pickle file exists or update filename in script |
| Validation errors | Script auto-removes problematic node types; check output |
| All detectors fail | Verify homogeneous conversion succeeded, check feature format |
| CSV not created | Check write permissions, ensure detector succeeded |

---

## Customization

**Use different pickle file:**
```python
with open('YOUR_FILE.pickle', 'rb') as f:
    graph_data = pickle.load(f)
```

**Change output directory:**
```python
output_filename = f"/path/to/output/anomaly_scores_{model.__class__.__name__}_{timestamp}.csv"
```

**Select specific detectors:**
```python
models = [DOMINANT, SCAN]  # Only DOMINANT and SCAN
```

**Set contamination rate:**
```python
model = DOMINANT()
model.fit(data=train_data, contamination=0.05)  # 5% anomalies
```

---

