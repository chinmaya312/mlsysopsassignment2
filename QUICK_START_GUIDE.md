# Quick Start Guide: Medicare K-Means|| + RF Implementation

## 🚀 Quick Setup (5 minutes)

### 1. Install Dependencies
```bash
# Core requirements
pip install pyspark==3.4.0 pandas numpy scikit-learn matplotlib seaborn

# Verify installation
python -c "import pyspark; print(f'PySpark {pyspark.__version__} installed')"
```

### 2. Download Medicare Data

**Option A: Direct Download**
```bash
# Visit this URL and download CSV:
https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers/data

# Look for: "Medicare Part D Prescribers - by Provider and Drug"
# File size: ~1.5GB (compressed)
```

**Option B: Using curl (if available)**
```bash
# Check data.cms.gov for the latest download link
# Update the URL below with current link
curl -O https://data.cms.gov/[actual-download-url].csv
```

### 3. Configure Notebook
```python
# Update these variables in Cell 4 of the notebook:

DATA_FILE = "your_downloaded_file.csv"  # Update with actual filename
SAMPLE_SIZE = 2_000_000  # Start with 2M rows for testing
```

### 4. Run Notebook
```bash
jupyter notebook medicare_hybrid_kmeans_rf_optimized.ipynb
```

---

## ⚙️ System Requirements

### Minimum Configuration
- **CPU:** 4 cores
- **RAM:** 8GB
- **Disk:** 5GB free space
- **Python:** 3.8+
- **Java:** JDK 8 or 11 (for Spark)

### Recommended Configuration
- **CPU:** 8+ cores
- **RAM:** 16GB
- **Disk:** 10GB free space
- **SSD:** For faster I/O

### Java Setup (if not installed)
```bash
# Check Java version
java -version

# If not installed (Ubuntu/Debian):
sudo apt-get install openjdk-11-jdk

# If not installed (macOS):
brew install openjdk@11

# If not installed (Windows):
# Download from: https://adoptium.net/
```

---

## 📊 Expected Results

### Performance Metrics (2M rows, 8 cores)

| Metric | Expected Range | Status |
|--------|----------------|--------|
| Sequential Time | 600-900s | Baseline |
| Spark Time | 150-300s | Target |
| **Speedup** | **3-5x** | **Goal** |
| **Efficiency** | **40-60%** | **Goal** |
| R² Score | 0.75-0.85 | Accuracy |
| RMSE | $500-$2000 | Error |

### Typical Runtime Breakdown
```
Phase                    Sequential    Spark       Speedup
──────────────────────────────────────────────────────────
Data Loading             30s           35s         0.85x
Feature Engineering      15s           10s         1.5x
K-Means Clustering       200s          50s         4.0x ✓
Random Forest Training   400s          100s        4.0x ✓
Prediction              20s           10s         2.0x
──────────────────────────────────────────────────────────
TOTAL                    665s          205s        3.2x ✓
```

---

## 🔧 Troubleshooting

### Common Issues & Solutions

#### Issue 1: Java Not Found
```
Error: JAVA_HOME is not set
```

**Solution:**
```bash
# Find Java installation
which java

# Set JAVA_HOME (Linux/Mac)
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64

# Set JAVA_HOME (Windows)
setx JAVA_HOME "C:\Program Files\Java\jdk-11"
```

#### Issue 2: Out of Memory
```
Error: Java heap space
```

**Solution 1: Reduce sample size**
```python
SAMPLE_SIZE = 1_000_000  # Instead of 2_000_000
```

**Solution 2: Increase memory**
```python
DRIVER_MEMORY = "8g"      # Instead of "4g"
EXECUTOR_MEMORY = "12g"   # Instead of "6g"
```

#### Issue 3: File Not Found
```
FileNotFoundError: [Errno 2] No such file or directory: 'MUP_DPR_...csv'
```

**Solution:**
```python
# Check file is in same directory as notebook
import os
print(os.listdir('.'))

# Update DATA_FILE with exact filename
DATA_FILE = "MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv"  # Example
```

#### Issue 4: Slow Performance
```
Spark taking longer than expected
```

**Solution:**
```python
# 1. Check number of cores
import multiprocessing
print(f"Cores available: {multiprocessing.cpu_count()}")

# 2. Increase executor cores
EXECUTOR_CORES = multiprocessing.cpu_count() - 1

# 3. Optimize partitions
optimal_partitions = EXECUTOR_CORES * 4
spark_train_df = spark_train_df.repartition(optimal_partitions)
```

#### Issue 5: Column Name Mismatch
```
KeyError: 'Tot_Drug_Cst'
```

**Solution:**
```python
# Check actual column names
print(df_pandas.columns.tolist())

# Update column names in prepare_medicare_features() function
# Look for columns containing 'cost' or 'cst'
cost_cols = [c for c in df_pandas.columns if 'cost' in c.lower()]
print(f"Cost columns found: {cost_cols}")
```

---

## 📈 Scaling Guide

### Small Dataset (1M rows)
```python
SAMPLE_SIZE = 1_000_000
N_CLUSTERS = 3
N_ESTIMATORS = 30
EXECUTOR_CORES = 4
```
**Expected:** ~5 min sequential, ~2 min Spark

### Medium Dataset (2M rows) - Recommended
```python
SAMPLE_SIZE = 2_000_000
N_CLUSTERS = 5
N_ESTIMATORS = 50
EXECUTOR_CORES = 8
```
**Expected:** ~10 min sequential, ~3 min Spark

### Large Dataset (10M rows)
```python
SAMPLE_SIZE = 10_000_000
N_CLUSTERS = 8
N_ESTIMATORS = 100
EXECUTOR_CORES = 16
EXECUTOR_MEMORY = "16g"
```
**Expected:** ~60 min sequential, ~15 min Spark

### Full Dataset (25M rows)
```python
SAMPLE_SIZE = 25_000_000
N_CLUSTERS = 10
N_ESTIMATORS = 100
EXECUTOR_CORES = 32
EXECUTOR_MEMORY = "32g"
DRIVER_MEMORY = "8g"
```
**Expected:** ~180 min sequential, ~40 min Spark
**Requires:** Distributed cluster (not local mode)

---

## 🎯 Optimization Tips

### For Maximum Speedup
```python
# 1. Use more cores
EXECUTOR_CORES = multiprocessing.cpu_count() - 1

# 2. Increase partitions
optimal_partitions = EXECUTOR_CORES * 8  # Instead of 4

# 3. Optimize caching
spark_train_assembled.persist(StorageLevel.MEMORY_ONLY)  # If enough RAM

# 4. Use Kryo serialization (already configured)
# Already in create_optimized_spark_session()

# 5. Reduce shuffle
.config("spark.sql.shuffle.partitions", str(EXECUTOR_CORES * 2))
```

### For Minimum Memory Usage
```python
# 1. Use serialized caching
.persist(StorageLevel.MEMORY_AND_DISK_SER)

# 2. Reduce sample size
SAMPLE_SIZE = 1_000_000

# 3. Fewer trees
N_ESTIMATORS = 30

# 4. Lower max depth
MAX_DEPTH = 10

# 5. Unpersist when done
spark_train_assembled.unpersist()
```

### For Best Accuracy
```python
# 1. More clusters (if data supports it)
N_CLUSTERS = 8

# 2. More trees
N_ESTIMATORS = 100

# 3. Deeper trees
MAX_DEPTH = 20

# 4. Feature engineering
# Add domain-specific features (specialty, geography, etc.)

# 5. Hyperparameter tuning
# Use CrossValidator with ParamGridBuilder
```

---

## 📝 Customization Guide

### Changing Number of Clusters
```python
# Experiment with different k values
N_CLUSTERS = 3  # Fewer phenotypes
N_CLUSTERS = 5  # Balanced (recommended)
N_CLUSTERS = 8  # More specialization
```

**Trade-offs:**
- **Fewer clusters:** Faster, less specialized
- **More clusters:** Slower, more specialized (better accuracy)

### Changing Random Forest Parameters
```python
# Conservative (fast, less accurate)
N_ESTIMATORS = 30
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 200

# Balanced (recommended)
N_ESTIMATORS = 50
MAX_DEPTH = 15
MIN_SAMPLES_SPLIT = 100

# Aggressive (slow, more accurate)
N_ESTIMATORS = 100
MAX_DEPTH = 20
MIN_SAMPLES_SPLIT = 50
```

### Switching Datasets

**From Medicare to Other Medical Data:**
```python
# 1. Load your data
df_pandas = pd.read_csv("your_medical_data.csv")

# 2. Identify numeric features
numeric_cols = df_pandas.select_dtypes(include=[np.number]).columns.tolist()

# 3. Identify target variable
target_col = 'your_cost_column'  # e.g., 'total_cost', 'treatment_cost'

# 4. Update feature_cols
feature_cols = [c for c in numeric_cols if c != target_col]

# 5. Run pipeline normally
```

---

## 🧪 Testing Checklist

Before running the full analysis:

- [ ] Java installed and JAVA_HOME set
- [ ] PySpark installed (version 3.4+)
- [ ] Medicare data downloaded and placed in directory
- [ ] DATA_FILE variable updated with correct filename
- [ ] Sufficient RAM (8GB minimum, 16GB recommended)
- [ ] Sufficient disk space (10GB)
- [ ] Notebook kernel restarted (if previous runs failed)

---

## 📞 Support & Resources

### Documentation
- **PySpark MLlib:** https://spark.apache.org/docs/latest/ml-guide.html
- **K-Means||:** https://theory.stanford.edu/~sergei/papers/vldb12-kmpar.pdf
- **Medicare Data:** https://data.cms.gov/

### Common Commands
```python
# Check Spark UI (while notebook running)
print(spark.sparkContext.uiWebUrl)
# Visit: http://localhost:4040

# Monitor memory usage
import psutil
print(f"RAM: {psutil.virtual_memory().percent}%")

# Check partition count
print(f"Partitions: {spark_train_df.rdd.getNumPartitions()}")

# View execution plan
spark_train_df.explain()
```

---

## 🎓 Understanding the Output

### Key Sections to Review

1. **Sequential K-Means Results**
   - Silhouette Score: Higher is better (>0.5 is good)
   - Davies-Bouldin Index: Lower is better (<2.0 is good)
   - Cluster distribution: Should be relatively balanced

2. **Distributed K-Means|| Results**
   - Compare WCSS with sequential (should be similar)
   - Check cluster distribution matches sequential

3. **Performance Analysis**
   - **Speedup:** Sequential time / Spark time
   - **Target:** ≥ 4x on 8 cores
   - **Good:** ≥ 2x
   - **Acceptable:** ≥ 1.5x

4. **Efficiency Analysis**
   - **Formula:** Speedup / Number of cores
   - **Target:** ≥ 50%
   - **Good:** ≥ 40%
   - **Acceptable:** ≥ 25%

5. **Model Accuracy**
   - **R² Score:** Higher is better (target ≥ 0.80)
   - **RMSE:** Lower is better (depends on cost scale)
   - Should be similar between sequential and Spark

---

## ✅ Success Criteria

Your implementation is successful if:

1. ✅ Notebook runs without errors
2. ✅ K-Means|| completes (no heap space errors)
3. ✅ Speedup ≥ 2x (good: ≥ 4x)
4. ✅ Efficiency ≥ 25% (good: ≥ 50%)
5. ✅ R² ≥ 0.70 (good: ≥ 0.80)
6. ✅ All visualizations render correctly

**If all criteria met: 🎉 SUCCESS!**

---

**Quick Start Version:** 1.0  
**Last Updated:** February 12, 2026  
**For:** ML System Optimization Assignment
