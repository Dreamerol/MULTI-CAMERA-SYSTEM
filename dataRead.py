import sys
import h5py # library for reading binary files

# shows what is inside the NYU Depth V2 file: python dataRead.py nyu_depth_v2_labeled.mat
if __name__ == "__main__":
    with h5py.File(sys.argv[1], "r") as f:
        images = f['images']
        depths = f['depths']
        print(images)
        print(depths)
