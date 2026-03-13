# Attention-Based-Cross-Domain-Hyperspectral-Image-Classification

A full-stack web application for testing pre-trained TensorFlow Hyperspectral Image (HSI) classifiers.

![HSI Classifier](https://img.shields.io/badge/HSI-Classifier-blue) ![Python](https://img.shields.io/badge/Python-3.10+-green) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![React](https://img.shields.io/badge/React-18-blue)

## Features

- 🎯 **Dataset Selection**: Choose from pre-configured Pavia datasets or upload custom .mat files
- 🚀 **Inference Engine**: Run predictions using pre-trained CNN model with attention mechanism
- 📊 **Comprehensive Metrics**: Overall Accuracy, Average Accuracy, Cohen's Kappa
- 🗺️ **Visualization**: Prediction maps with legends and confusion matrices
- 📋 **Classification Report**: Per-class precision, recall, and F1 scores
- 🔧 **Debug Log**: Track processing steps in real-time
- 📥 **Download**: Export prediction maps as PNG

## System Requirements

### Backend
- Python 3.10+
- TensorFlow 2.x
- 8GB+ RAM (for large datasets)
- GPU recommended for faster inference

### Frontend
- Node.js 18+
- npm or yarn

## Quick Start

### 1. Install Backend Dependencies

```bash
cd Application/backend
pip install -r requirements.txt
```

### 2. Start Backend Server

```bash
cd Application/backend
python -m uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. View API docs at `/docs`.

### 3. Install Frontend Dependencies

```bash
cd Application/frontend
npm install
```

### 4. Start Frontend Development Server

```bash
npm run dev
```

Open `http://localhost:5173` in your browser.

## Available Datasets

### Pre-installed (Ready to use)
| Dataset | Dimensions | Bands | Classes |
|---------|-----------|-------|---------|
| Pavia University | 610×340 | 103 | 9 |
| Pavia Centre | 1096×715 | 102 | 9 |

### Download Additional Datasets

Download .mat files and place them in the `model_data/` folder:

| Dataset | Download Link |
|---------|--------------|
| Indian Pines | [EHU Repository](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Indian_Pines) |
| Salinas | [EHU Repository](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Salinas) |
| Kennedy Space Center | [EHU Repository](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Kennedy_Space_Center) |
| Houston 2013 | [IEEE GRSS](https://hyperspectral.ee.uh.edu/?page_id=459) |
| Botswana | [EHU Repository](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Botswana) |

## File Structure

```
Harshan/
├── model_data/
│   ├── cnn_attention_indian_pines.keras  # Pre-trained CNN model
│   ├── scaler.pkl                        # StandardScaler
│   ├── pca.pkl                           # PCA transformer (30 components)
│   ├── PaviaU.mat                        # Pavia University data
│   ├── PaviaU_gt.mat                     # Ground truth labels
│   ├── Paviac.mat                        # Pavia Centre data
│   └── Paviac_gt.mat                     # Ground truth labels
└── Application/
    ├── backend/
    │   ├── main.py                       # FastAPI application
    │   ├── routes.py                     # API endpoints
    │   ├── hsi_infer.py                  # Core inference module
    │   ├── config.py                     # Configuration
    │   ├── schemas.py                    # Pydantic models
    │   ├── datasets.json                 # Dataset registry
    │   └── requirements.txt              # Python dependencies
    └── frontend/
        ├── src/
        │   ├── App.jsx                   # Main application
        │   ├── pages/
        │   │   ├── InferencePage.jsx     # Classification interface
        │   │   └── DatasetManager.jsx    # Dataset management
        │   └── components/
        │       ├── MetricsPanel.jsx      # OA, AA, Kappa display
        │       ├── PredictionMap.jsx     # Map visualization
        │       ├── ConfusionMatrix.jsx   # CM heatmap
        │       ├── ClassificationReport.jsx
        │       └── DebugLog.jsx          # Processing log
        └── package.json
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/datasets` | List all datasets |
| POST | `/api/load_model` | Load model into memory |
| POST | `/api/run_inference` | Run classification |
| POST | `/api/upload` | Upload custom dataset |
| POST | `/api/datasets` | Register new dataset |

### Example: Run Inference

```bash
curl -X POST http://localhost:8000/api/run_inference \
  -H "Content-Type: application/json" \
  -d '{"dataset_id": "pavia_u", "compare_ground_truth": true}'
```

### Response Format

```json
{
  "success": true,
  "message": "Inference completed successfully",
  "prediction_map_url": "/static/outputs/pred_map_abc123.png",
  "confusion_matrix_url": "/static/outputs/confusion_matrix_abc123.png",
  "metrics": {
    "oa": 0.85,
    "aa": 0.82,
    "kappa": 0.78
  },
  "class_report": {...},
  "debug_log": [...]
}
```

## Processing Pipeline

1. **Load Artifacts**: Model, StandardScaler, PCA transformer
2. **Preprocess Data**: Load .mat file, apply scaler → PCA transformation
3. **Extract Patches**: 9×9 patches in memory-efficient chunks
4. **Run Prediction**: CNN inference in batches (256 samples)
5. **Generate Outputs**: Prediction map PNG, confusion matrix, metrics

## Configuration

Edit `backend/config.py` to adjust:

```python
PATCH_SIZE = 9        # Spatial window size
NUM_PCA = 30          # PCA components
CHUNK_ROWS = 100      # Rows per chunk (memory optimization)
BATCH_PRED = 256      # Prediction batch size
```

## Notes

- First inference takes longer as model loads into memory
- Large datasets (e.g., Pavia Centre) may require 16GB+ RAM
- GPU acceleration significantly improves inference speed
- Cross-domain testing uses source scaler/PCA directly on target data

## License

This project is for educational and research purposes.
