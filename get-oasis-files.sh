#!/bin/bash

SCRIPT_PATH=$(realpath $(dirname "$0"))
TMPDIR=$SCRIPT_PATH/tmp
DEST=$TMPDIR/OASIS
N_DISCS=12
TARGET_MD5SUM=b83ac56de2bfadf85ed23278d5be6831

mkdir -p $TMPDIR

if [ -f $DEST/.md5sum ]; then
    if [ "$(cat $DEST/.md5sum)" = "$TARGET_MD5SUM" ]; then
        echo "Already downloaded"
        exit 0
    fi
fi

echo "Downloading..."
echo "This will take a while"
sleep 1

# Clear out destination directory
[ -e $DEST ] && rm -rf $DEST
mkdir -p $DEST

# Download and extract data discs
get_disc() {
    echo "Downloading disc $1/$N_DISCS..."
    wget -q -O $TMPDIR/oasis_cross-sectional_disc$1.tar.gz https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc$1.tar.gz
    echo "Extracting disc $1/$N_DISCS..."
    tar xzf $TMPDIR/oasis_cross-sectional_disc$1.tar.gz -C $TMPDIR/
    mv $TMPDIR/disc$1/* $DEST/
    rm -rf $TMPDIR/disc$1/
    rm -f $TMPDIR/oasis_cross-sectional_disc$1.tar.gz
    echo "Finished retrieving disc $1/$N_DISCS"
}
for i in $(seq 1 $(($N_DISCS-1))); do
    get_disc $i & sleep 60
done
get_disc $N_DISCS

# Get metadata spreadsheet
echo "Downloading metadata spreadsheet..."
wget -q -O $DEST/oasis_cross-sectional-5708aa0a98d82080.xlsx https://sites.wustl.edu/oasisbrains/files/2024/04/oasis_cross-sectional-5708aa0a98d82080.xlsx
echo "Finished retrieving metadata spreadsheet"

# Save md5sum of file paths and hashes (to signal that the download is done and provide a way to verify if needed)
echo "Checking download integrity..."
cd $DEST
md5sum -b $(find . -type f ! -iname '.md5sum') | cut -d' ' -f1 | md5sum -b | cut -d' ' -f1 >$DEST/.md5sum
if [ "$(cat $DEST/.md5sum)" != "$TARGET_MD5SUM" ]; then
    echo "There was an integrity issue with the download"
    echo "Check to make sure there are no connectivity problems and try again"
    exit 1
fi

echo "All done"
exit 0
