#! /bin/bash

pip install dvc[gcp]

git init 
dvc init

dvc remote add -d gcs_remote bucket_uri
