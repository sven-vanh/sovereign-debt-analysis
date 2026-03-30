#!/bin/bash
set -e
cd calibrator
echo "Instantiating project..."
julia --project=. 00_instantiate_project.jl
echo "Downloading data from Zenodo..."
julia --project=. 01a_download_zenodo_tables.jl
echo "Preprocessing Eurostat tables..."
julia --project=. 02_preprocess_raw_eurostat_tables.jl
echo "Creating calibration data for France..."
julia --project=. 03_create_calibration_data.jl
echo "Moving data folder..."
cd ..
cp -r calibrator/data .
echo "Setup complete."
