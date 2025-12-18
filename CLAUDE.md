# CLAUDE.md - AI Assistant Guide

## Project Overview

This is a **Java Deep Learning project** using **Deeplearning4j (DL4J)** for CSV-based binary classification with GPU/CUDA support. The project demonstrates a neural network trained on tabular data for classification tasks.

## Repository Structure

```
/home/user/test/
├── CSVExam.java       # Main neural network implementation
├── README.md          # Project readme (minimal)
├── CLAUDE.md          # This file - AI assistant guide
├── ftpso.jpg          # Project-related image
├── nvidia-smi.jpg     # GPU monitoring screenshot
├── screen.png         # Application screenshot
├── screen2.png        # Application screenshot
└── screen3.png        # Application screenshot
```

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Java |
| ML Framework | Deeplearning4j (DL4J) 1.0.0-alpha |
| Data Processing | DataVec (CSV parsing) |
| GPU Support | CUDA (via ND4J-JITA) |
| Build Tool | Maven (implied by package structure) |
| Logging | SLF4J |

## Key Source Files

### CSVExam.java

The main application file containing:

- **Package**: `test`
- **Purpose**: Binary classification neural network
- **Data Format**: CSV files with 2 input features and 1 label column

#### Neural Network Architecture

```
Input Layer  → 2 neurons (features)
Dense Layer 1 → 3 neurons (TANH activation)
Dense Layer 2 → 3 neurons (TANH activation)
Output Layer  → 2 neurons (SOFTMAX, binary classification)
```

#### Key Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 10,000 |
| Epochs | 100 |
| Learning Rate | 0.1 |
| Optimizer | SGD |
| Weight Init | Xavier |
| Regularization | L2 (1e-4) |
| Loss Function | Negative Log Likelihood |

## Data Requirements

The application expects CSV files at these paths:
- **Training data**: `/home/ubuntu/download/dl4j-1.0.0-alpha/csv/train.csv`
- **Test data**: `/home/ubuntu/download/dl4j-1.0.0-alpha/csv/test.csv`

CSV format:
- Column 0: Feature 1
- Column 1: Feature 2
- Column 2: Label (0 or 1)

## Development Guidelines

### Code Conventions

1. **Package naming**: Use lowercase (`test`)
2. **Logging**: Use SLF4J Logger pattern
3. **Comments**: Inline comments for configuration explanation
4. **Data type**: Use FLOAT for GPU compatibility (`DataBuffer.Type.FLOAT`)

### When Modifying Code

1. **File paths**: Update CSV paths in lines 55 and 58 for your environment
2. **GPU config**: CUDA configuration is in lines 46-48 (multi-GPU disabled by default)
3. **Network architecture**: Modify layers in lines 87-93
4. **Hyperparameters**: Adjust in lines 63-76 and 84-85

### Dependencies (for pom.xml)

```xml
<!-- Key dependencies needed -->
<dependency>
    <groupId>org.deeplearning4j</groupId>
    <artifactId>deeplearning4j-core</artifactId>
    <version>1.0.0-alpha</version>
</dependency>
<dependency>
    <groupId>org.nd4j</groupId>
    <artifactId>nd4j-cuda-9.2-platform</artifactId>
    <version>1.0.0-alpha</version>
</dependency>
<dependency>
    <groupId>org.datavec</groupId>
    <artifactId>datavec-api</artifactId>
    <version>1.0.0-alpha</version>
</dependency>
```

## Build & Run

### Prerequisites

1. Java 8+ JDK
2. Maven
3. NVIDIA GPU with CUDA 9.2+ (for GPU acceleration)
4. CUDA Toolkit and cuDNN installed

### Compilation

```bash
mvn clean package
```

### Execution

```bash
java -cp target/classes:target/dependency/* test.CSVExam
```

Or with Maven:
```bash
mvn exec:java -Dexec.mainClass="test.CSVExam"
```

## Common Tasks for AI Assistants

### 1. Modifying Network Architecture

Edit the `MultiLayerConfiguration` builder (lines 80-95):
- Add layers with `.layer(n, new DenseLayer.Builder()...)`
- Change activation functions via `.activation(Activation.RELU)`
- Modify layer sizes with `.nIn()` and `.nOut()`

### 2. Changing Data Source

Update file paths in lines 55 and 58:
```java
trainReader.initialize(new FileSplit(new File("YOUR_TRAIN_PATH")));
testReader.initialize(new FileSplit(new File("YOUR_TEST_PATH")));
```

### 3. Adjusting Training Parameters

- **Epochs**: Line 114 (`for(int i=0; i<100; i++ )`)
- **Batch size**: Line 63 (`int batchSize = 10000`)
- **Learning rate**: Line 84 (`.updater(new Sgd(0.1))`)

### 4. Enabling Multi-GPU

Uncomment lines 47-48:
```java
cudaConf.allowMultiGPU(true);
cudaConf.allowCrossDeviceAccess(true);
```

### 5. Enabling Parallel Training

Uncomment the ParallelWrapper code (lines 102-111) and adjust worker count.

## Potential Issues & Solutions

| Issue | Solution |
|-------|----------|
| CUDA not found | Install CUDA Toolkit, set `CUDA_HOME` |
| Out of memory | Reduce `batchSize` or use CPU backend |
| File not found | Update CSV paths to match your system |
| Slow training | Enable GPU, increase batch size |

## Code Quality Notes

- The test iterator incorrectly uses `trainReader` (line 66) - should use `testReader`
- Commented code for parallel wrapper and alternative paths should be cleaned up
- Consider externalizing file paths to configuration

## Git Workflow

- Main development happens on feature branches
- Commit messages should describe the change purpose
- Keep commits atomic and focused

## Additional Resources

- [Deeplearning4j Documentation](https://deeplearning4j.konduit.ai/)
- [ND4J User Guide](https://deeplearning4j.konduit.ai/nd4j/overview)
- [DataVec Documentation](https://deeplearning4j.konduit.ai/datavec/overview)
