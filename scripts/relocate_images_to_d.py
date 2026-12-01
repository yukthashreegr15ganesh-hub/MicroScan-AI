"""
Move extracted sewage dataset images from C: drive to D: drive staging
and create an NTFS directory junction so C: path remains transparently accessible.
"""

import os
import shutil
import subprocess

src_img = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage\images'
dst_img = r'D:\microscan_staging\microplastics_sewage_images'

def main():
    if not os.path.exists(dst_img):
        print(f"Moving {src_img} -> {dst_img}...")
        shutil.move(src_img, dst_img)
        print("Move completed.")
    else:
        print("Destination already exists on D:.")

    if not os.path.exists(src_img):
        cmd = f'cmd.exe /c mklink /J "{src_img}" "{dst_img}"'
        print("Creating junction:", cmd)
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print("mklink output:", res.stdout, res.stderr)
        
    c = shutil.disk_usage('C:\\')
    print(f"C: Drive Free Space: {c.free / 1e9:.2f} GB")
    print(f"Verified files accessible via junction: {len(os.listdir(src_img))}")

if __name__ == "__main__":
    main()
