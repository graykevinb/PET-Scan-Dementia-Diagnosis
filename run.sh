source /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate dl
jupyter nbconvert --to script monai_adni_kevin.ipynb
python3 monai_adni_kevin.py
