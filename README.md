# Dementia Detection
Our model predicts whether a 3D scan has dementia. It takes in scans in the NIFTI format. 

### About Us
We built this project at MSOE (Milwaukee School of Engineering) as our senior project over the span of two semesters.

**Team Members:**
- Robert Bardunias (Advisor)
- Ayden Barber
- Joseph Beattie
- Kevin Gray
- Kalki Sarangan
- Kade Swenson
- Devyn Turner

## Installation
This project targets Python 3.12+

Run ```pip install -r requirements.txt``` in your virtual environment.

# Training Pipeline

## Dataset
Due to licensing and the sheer scale of the dataset you will need to download the dataset separately.

We used 3D PET Scans from ADNI.

### Obtaining
1. Request access from [ADNI's website.](https://adni.loni.usc.edu/data-samples/adni-data/#AccessData)
2. 

### 1. Uncompressing Dataset
We found that the CPU bottleneck of uncompressing each scan exceeded the network I/O bottleneck of transferring the uncompressed files. If your setup has slow networking or ultra fast CPUs you may skip uncompressing.

**Uncompress Dataset**: ```find . -name "*.nii.gz" -print0 | xargs -0 -n 1 -P <CPU_CORES> pigz -d -k```

Then delete all compressed files with ```rm *.nii.gz```. Be **cautious** and ensure you type this command correctly and only after decompressing your dataset.

### 2. Splitting Train & Validation by Subjects not Scans
Many subjects have multiple brain scans in our dataset. We decided to keep them however we split the dataset by subjects to ensure no data leakage between training and validation.

```split_by_subject()``` in ```splitter.py``` is called to do the splitting.

### 3. Registration and Skull Stripping
// TODO & Implement
We apply a registration to make the scans more consistent and strip the skull to allows the model to only learn from the brain tissue.

### Training
We trained our model on ROSIE -- MSOE's HPC cluster.
We used slurm to train on 16 H100s in parallel. Training can be done on lower cost hardware by lowering batch size.

Although this is not a tutorial on distributed node training we have included scripts for doing so on ROSIE using slurm and some basic documentation on how to modify them to your needs.

Here's recommended batch_sizes for 
- 16 GB
- 32 GB
- 80 GB

You can estimate batch size by: **INSERT FORMULA HERE**
```sbatch train.sbatch --batch_size 16 --epochs 100 --gpus```

If you don't have access to a HPC setup you can run simply run:
```python3 train.py --batch_size 16 --epochs 100```

### Predict
Our model is small so inference can be done any hardware that can install the dependencies.

```python3 predict.py scan.nifti```

# Results
// TODO Reach 90%
currently 80% accuracy. I think we can go world class :D