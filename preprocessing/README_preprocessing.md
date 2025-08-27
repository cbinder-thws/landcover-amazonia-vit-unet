The preprocessing was performed using the scripts in the preprocessing folder in the following order:

- 1_Create_Sentinel-Stack.ipynb   (ArcGIS Pro Notebook, Copyright by Maximilian Hell): Processes Sentinel-2 data and creates a combined stack of Sentinel-1 and Sentinel-2 bands

- ArcGIS Pro (manual step): Cloud masking of the stacked Sentinel-1 and Sentinel-2 files using manually digitized cloud masks (shape files) and the "Extract by Mask" tool from the Spatial Anaylst Toolbox

- 2_Export-CliptoCM-Patches.ipynb (ArcGIS Pro Notebook): Exports S1-S2 stack and labels from ArcGIS Pro Geodatabase, applies cloudmasks to the exported land cover label maps, creates patches of 224x224 pixel size 

- 3_Filter-Tiles.py : Filters and copies valid image-label pairs from a dataset

- 4_Batchwise-Dataset-Prep.py : Prepares datasets in memory-safe batches and merges them after

- 5_Serialize-Datasets-Pipeline.py : Utilizes script 4_Batchwise-Dataset-Prep.py to prepare datasets for training, validation and testing

- 6_Ser-Dataset-Statistics.py : Creates statistics and visualizations of serialized datasets