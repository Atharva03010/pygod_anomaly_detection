import pickle
import torch
import numpy as np
from torch_geometric.data import HeteroData, Data
import os
import json
import pygod
import csv

print("=" * 80)
print("PICKLE FILE ANALYSIS - LOADING AND INITIAL INSPECTION")
print("=" * 80)

# Load GRAPH.pickle - the HeteroData object
print("\n3. LOADING GRAPH.pickle (HeteroData Object)")
print("-" * 80)

with open('GRAPH_HASHTAG_SMALL.pickle', 'rb') as f:
    graph_data = pickle.load(f)

print(f"Type: {type(graph_data)}")
print(f"Graph data:\n{graph_data}\n")

if isinstance(graph_data, HeteroData):
    print("Node types:", graph_data.node_types)
    print("Edge types:", graph_data.edge_types)
    
    print("\n" + "=" * 80)
    print("NODE INFORMATION:")
    print("=" * 80)
    for node_type in graph_data.node_types:
        node_data = graph_data[node_type]
        print(f"\nNode type: {node_type}")
        print(f"  - num_nodes: {node_data.num_nodes}")
        if hasattr(node_data, 'x') and node_data.x is not None:
            print(f"  - feature shape (x): {node_data.x.shape}")
        if hasattr(node_data, 'y') and node_data.y is not None:
            print(f"  - label shape (y): {node_data.y.shape}")
        if hasattr(node_data, 'train_mask') and node_data.train_mask is not None:
            print(f"  - train_mask: {node_data.train_mask.shape}, sum={node_data.train_mask.sum()}")
        if hasattr(node_data, 'test_mask') and node_data.test_mask is not None:
            print(f"  - test_mask: {node_data.test_mask.shape}, sum={node_data.test_mask.sum()}")
    
    print("\n" + "=" * 80)
    print("EDGE INFORMATION:")
    print("=" * 80)
    for edge_type in graph_data.edge_types:
        edge_data = graph_data[edge_type]
        print(f"\nEdge type: {edge_type}")
        if hasattr(edge_data, 'edge_index') and edge_data.edge_index is not None:
            print(f"  - edge_index shape: {edge_data.edge_index.shape}")
            print(f"  - number of edges: {edge_data.edge_index.shape[1]}")


print("\n" + "=" * 80)
print("SECTION 2: VALIDATION AND COMPATIBILITY CHECK")
print("=" * 80)

def validate_hetero_data(data):
    """Validate HeteroData for PyGOD compatibility"""
    issues = []
    
    # Check all node types have num_nodes set
    for node_type in data.node_types:
        node_data = data[node_type]
        if node_data.num_nodes is None:
            issues.append(f"Node type '{node_type}' has num_nodes = None")
        
        # Check features
        if not hasattr(node_data, 'x') or node_data.x is None:
            issues.append(f"Node type '{node_type}' has no features (x)")
        elif len(node_data.x.shape) != 2:
            issues.append(f"Node type '{node_type}' features are not 2D: {node_data.x.shape}")
        elif node_data.x.shape[0] != node_data.num_nodes:
            issues.append(f"Node type '{node_type}' feature count mismatch: {node_data.x.shape[0]} vs num_nodes {node_data.num_nodes}")
    
    # Check edge indices
    for edge_type in data.edge_types:
        edge_data = data[edge_type]
        if not hasattr(edge_data, 'edge_index') or edge_data.edge_index is None:
            issues.append(f"Edge type '{edge_type}' has no edge_index")
        elif len(edge_data.edge_index.shape) != 2 or edge_data.edge_index.shape[0] != 2:
            issues.append(f"Edge type '{edge_type}' edge_index shape incorrect: {edge_data.edge_index.shape}")
    
    return issues

# Validate the loaded graph
validation_issues = validate_hetero_data(graph_data)

print("\nValidation Results:")
if validation_issues:
    print(f"Found {len(validation_issues)} issues:")
    for issue in validation_issues:
        print(f"  ⚠ {issue}")
else:
    print("✓ All validation checks passed!")


print("\n" + "=" * 80)
print("SECTION 3: PREPARING DATA FOR PYGOD")
print("=" * 80)

# Step 1: Remove problematic node types and their edges
print("\nStep 1: Cleaning graph by removing incomplete node types...")
problematic_types = []
pyg_data = graph_data
for node_type in list(pyg_data.node_types):
    node_data = pyg_data[node_type]
    has_features = hasattr(node_data, 'x') and node_data.x is not None
    has_num_nodes = hasattr(node_data, 'num_nodes') and node_data.num_nodes is not None
    
    if not has_features or not has_num_nodes:
        problematic_types.append(node_type)
        print(f"  ⚠ Removing node type '{node_type}' (has_features={has_features}, has_num_nodes={has_num_nodes})")
        del pyg_data[node_type]

# Remove edges connected to removed node types
print("\nStep 2: Removing edges connected to removed node types...")
edges_to_remove = []
for edge_type in list(pyg_data.edge_types):
    src_type, relation, dst_type = edge_type
    if src_type in problematic_types or dst_type in problematic_types:
        edges_to_remove.append(edge_type)
        del pyg_data[edge_type]

if edges_to_remove:
    print(f"  ✓ Removed {len(edges_to_remove)} edge types")
else:
    print(f"  ✓ No problematic edges to remove")

# Step 2: Verify remaining node types
print("\nStep 3: Verifying remaining node types...")
print(f"  Node types in cleaned graph: {pyg_data.node_types}")
for node_type in pyg_data.node_types:
    node_data = pyg_data[node_type]
    print(f"  - {node_type}: {node_data.num_nodes} nodes, {node_data.x.shape[1]} features")

# Step 3: Convert HeteroData to homogeneous Data
print("\nStep 4: Converting HeteroData to homogeneous Data...")
homogeneous_data = None
node_mapping = {}

try:
    homogeneous_data = pyg_data.to_homogeneous()
    print(f"  ✓ Conversion successful!")
    print(f"    - Total nodes: {homogeneous_data.num_nodes}")
    print(f"    - Total edges: {homogeneous_data.num_edges}")
    print(f"    - Feature dimension: {homogeneous_data.x.shape[1]}")
except Exception as e:
    print(f"  ✗ Conversion failed: {e}")
    import traceback
    traceback.print_exc()

# Step 4: Create node type mapping for result interpretation
print("\nStep 5: Creating node type mapping for result interpretation...")
if homogeneous_data is not None:
    current_idx = 0
    for node_type in pyg_data.node_types:
        num_nodes = pyg_data[node_type].num_nodes
        node_mapping[node_type] = (current_idx, current_idx + num_nodes)
        print(f"  - {node_type}: indices {current_idx} to {current_idx + num_nodes - 1}")
        current_idx += num_nodes
    
    print(f"\n✓ Node mapping created successfully")
else:
    print(f"  ✗ Cannot create node mapping - homogeneous data unavailable")

# Summary
print(f"\n{'='*80}")
print("SECTION 3 SUMMARY")
print(f"{'='*80}")
if homogeneous_data is not None:
    print(f"✓ Graph preparation complete:")
    print(f"  - Cleaned node types: {list(pyg_data.node_types)}")
    print(f"  - Homogeneous graph nodes: {homogeneous_data.num_nodes}")
    print(f"  - Homogeneous graph edges: {homogeneous_data.num_edges}")
    print(f"  - Feature dimension: {homogeneous_data.x.shape[1]}")
    print(f"  - Node mapping entries: {len(node_mapping)}")
else:
    print(f"✗ Graph preparation failed - see errors above")



print("\n" + "=" * 80)
print("SECTION 4: TRAIN/TEST SPLIT PREPARATION")
print("=" * 80)

# Extract masks if available (only from remaining node types)
train_mask = None
test_mask = None

if 'tweet' in pyg_data.node_types:
    tweet_data = pyg_data['tweet']
    if hasattr(tweet_data, 'train_mask') and tweet_data.train_mask is not None:
        train_mask = tweet_data.train_mask.cpu().numpy()
        print(f"\n✓ Found train_mask: {train_mask.sum()} training nodes out of {len(train_mask)}")
    if hasattr(tweet_data, 'test_mask') and tweet_data.test_mask is not None:
        test_mask = tweet_data.test_mask.cpu().numpy()
        print(f"✓ Found test_mask: {test_mask.sum()} test nodes out of {len(test_mask)}")

# Create data splits
print("\nCreating train/test data splits...")

if homogeneous_data is not None:
    if train_mask is not None and test_mask is not None:
        # Create subgraphs for train and test data
        try:
            train_nodes = torch.tensor(np.where(train_mask)[0])
            test_nodes = torch.tensor(np.where(test_mask)[0])
            
            # Adjust indices based on node mapping
            # In homogeneous data, tweet nodes start after user nodes
            user_count = node_mapping.get('user', (0, 0))[1] - node_mapping.get('user', (0, 0))[0]
            train_nodes_adjusted = train_nodes + user_count
            test_nodes_adjusted = test_nodes + user_count
            
            train_data = homogeneous_data.subgraph(train_nodes_adjusted)
            test_data = homogeneous_data.subgraph(test_nodes_adjusted)
            
            print(f"  ✓ Train data: {train_data.num_nodes} nodes, {train_data.num_edges} edges")
            print(f"  ✓ Test data: {test_data.num_nodes} nodes, {test_data.num_edges} edges")
        except Exception as e:
            print(f"  ⚠ Could not create subgraphs: {e}")
            print(f"  Using full data for training instead")
            train_data = homogeneous_data
            test_data = homogeneous_data
    else:
        print("  ℹ No train/test masks found, using full data for training")
        train_data = homogeneous_data
        test_data = homogeneous_data
        
    print(f"\nFinal data shapes:")
    print(f"  - Training data: {train_data.x.shape[0]} nodes, {train_data.x.shape[1]} features")
    print(f"  - Test data: {test_data.x.shape[0]} nodes, {test_data.x.shape[1]} features")
else:
    print("  ✗ Homogeneous data not available, cannot create splits")
    train_data = None
    test_data = None


print("\n" + "=" * 80)
print("SECTION 6: RUNNING PYGOD ANOMALY DETECTION (Simplified)")
print("=" * 80)

from pygod.detector import Radar, AdONE, SCAN, DOMINANT, ANOMALOUS, DONE
from pygod.metric import eval_roc_auc, eval_precision_at_k, eval_recall_at_k, eval_f1, eval_average_precision
if homogeneous_data is not None:
    print("\nGraph Statistics:")
    print(f"  - Nodes: {homogeneous_data.num_nodes}")
    print(f"  - Edges: {homogeneous_data.num_edges}")
    print(f"  - Sparsity: {1 - (homogeneous_data.num_edges * 2) / (homogeneous_data.num_nodes ** 2):.4f}")
    
    print("\n⚠ Using lightweight detector (no sparse dependencies required)")
    print("  Trying multiple detectors in order of preference...\n")
    
    model = None
    detector_name = None
    
    models = [DOMINANT, Radar, AdONE, SCAN, ANOMALOUS, DONE]
    # Fallback to simple Isolation Forest based detector
    
    # print("✓ Using simple Isolation Forest detector (PyGOD-independent)\n")
    # from sklearn.ensemble import IsolationForest
    # detector_name = "IsolationForest"
    # model = None  # We'll use sklearn directly
    # if detector_name == "IsolationForest":
    #     # Use node features with Isolation Forest
    #     X = train_data.x.detach().cpu().numpy()
    #     iso_forest = IsolationForest(contamination=0.1, random_state=42, n_jobs=-1)
    #     train_scores = -iso_forest.score_samples(X)  # Negate so higher = more anomalous
    #     train_pred = iso_forest.predict(X)
    #     train_pred = (train_pred == -1).astype(int)  # Convert to 0/1
        
    #     # Create a simple model-like object to store results
    #     class SimpleModel:
    #         def __init__(self):
    #             self.threshold_ = np.percentile(train_scores, 90)
    #             self.decision_score_ = train_scores
    #             self.decision_label_ = train_pred
        
    #     model = SimpleModel()

    for model_class in models:
        try:
            print(f"\nAttempting to use detector: {model_class.__name__}")
            # Train the model
            print("\nTraining detector on training data...")
            # Use PyGOD detector
            model=model_class()
            model.fit(data=train_data)
            print("✓ Training completed")

            # Get outlier scores on training data
            train_scores = model.decision_score_
            print("\nGenerating anomaly scores...")
            print(f"✓ Training scores shape: {train_scores.shape}")
            print(f"  - Min score: {train_scores.min():.4f}")
            print(f"  - Max score: {train_scores.max():.4f}")
            print(f"  - Mean score: {train_scores.mean():.4f}")
            print(f"  - Std score: {train_scores.std():.4f}")
            print(f"  - Threshold: {model.threshold_:.4f}")
            
            # Get predictions
            train_pred = model.label_
            print(f"\n✓ Predictions generated")
            print(f"  - Total nodes: {len(train_pred)}")
            print(f"  - Anomalies detected: {int(train_pred.sum())}")
            print(f"  - Normal nodes: {len(train_pred) - int(train_pred.sum())}")

            # Section for metrics evaluation
            print("\n" + "=" * 80)
            print(f"SECTION 7: METRICS EVALUATION FOR {model.__class__.__name__}")
            print("=" * 80)
            
            # Note: Since we don't have ground truth labels, we use the model's own predictions
            # as y_true for demonstration purposes. This will result in perfect scores.
            y_true = train_pred # Using model's prediction as ground truth
            y_score = train_scores

            

            roc_auc = eval_roc_auc(y_true, y_score)
            print(f"ROC AUC: {roc_auc:.4f}")
            f1 = eval_f1(y_true, train_pred)
            print(f"F1 Score: {f1:.4f}")
            average_precision=eval_average_precision(y_true, y_score)
            print(f"Average Precision: {average_precision:.4f}")

            for k in [10, 20, 50, 100]:
                if k <= int(y_true.sum()):
                    precision_at_k = eval_precision_at_k(y_true, y_score, k=k)
                    recall_at_k = eval_recall_at_k(y_true, y_score, k=k)
                    print(f"Precision@{k}: {precision_at_k:.4f}")
                    print(f"Recall@{k}: {recall_at_k:.4f}")

            # Section for saving anomaly scores to CSV
            print("\n" + "=" * 80)
            print("SECTION 8: SAVING ANOMALY SCORES TO CSV")
            print("=" * 80)
            
            try:
                # Create a list to store node data
                node_data_list = []
                
                # Iterate through all nodes
                for node_idx in range(len(train_scores)):
                    node_data_list.append({
                        'node_id': node_idx,
                        'anomaly_score': float(train_scores[node_idx]),
                        'is_anomaly': int(train_pred[node_idx]),
                        'threshold': float(model.threshold_)
                    })
                
                # Determine output filename based on detector name
                from datetime import datetime
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_filename = f"anomaly_scores_{model.__class__.__name__}_{timestamp}.csv"
                
                # Write to CSV using csv module
                with open(output_filename, 'w', newline='') as csvfile:
                    fieldnames = ['node_id', 'anomaly_score', 'is_anomaly', 'threshold']
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    
                    writer.writeheader()
                    writer.writerows(node_data_list)
                
                print(f"\n✓ Anomaly scores saved successfully!")
                print(f"  - Output file: {output_filename}")
                print(f"  - Total nodes exported: {len(node_data_list)}")
                print(f"  - File location: {os.path.abspath(output_filename)}")
                
            except Exception as e:
                print(f"✗ Error saving anomaly scores to CSV: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"✗ Error during anomaly detection with {model_class.__name__}: {e}")
            import traceback
            traceback.print_exc()
else:
    print("✗ Homogeneous data not available")


