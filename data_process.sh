#!/bin/bash

# Defaults
scans_dir='NONE'
output_dir='NONE'

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --scans_dir)
    scans_dir="$2"
    shift 2
    ;;
    --output_dir)
    output_dir="$2"
    shift 2
    ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

if [ "$scans_dir" == "NONE" ]; then
    echo "Please add all arguments"
    exit 1
fi

if [ "$scans_dir" == "NONE" ]; then
    echo "Please add all arguments"
    exit 1
fi
# Example usage
echo $scans_dir

mkdir -p "$output_dir"
mkdir -p "$output_dir/AD"
mkdir -p "$output_dir/CN"
mkdir -p "$output_dir/MCI"
mkdir -p "$output_dir/SMC"

echo "Copying AD"
ls "$scans_dir" | grep "AD" | while read filename; do
    mv "$scans_dir/$filename" "$output_dir/AD/"
done
echo "Copying CN"
ls "$scans_dir" | grep "CN" | while read filename; do
    mv "$scans_dir/$filename" "$output_dir/CN/"
done
echo "Copying MCI"
ls "$scans_dir" | grep "MCI" | while read filename; do
    mv "$scans_dir/$filename" "$output_dir/MCI/"
done
echo "Copying SMC"
ls "$scans_dir" | grep "SMC" | while read filename; do
    mv "$scans_dir/$filename" "$output_dir/SMC/"
done