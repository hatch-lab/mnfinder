# Emily's guide to using MNFinder for those new to python (like me): Windows edition

These instructions are for Windows 10 and 11 using **PowerShell**. Mac users, see `MNFinder-instructions-for-new-python-users.md`.

## Input Images
MNFinder is designed to work on single section (or single projection) fluorescent images of DNA in adherent cultured cells. Both single channel and multichannel images can be used as input. MNFinder has been run successfully on images with micronucleus (MN) frequencies as low as 1% MN positive cells and as high as 70%.

For best results, imaged cells should be in a single layer, with a confluency up to 80%.

MNFinder can take any image resolution or image size as input. However, prior to analysis, images should be resized to a scale between 1.55 - 2.8 px/um (i.e. shorter nuclei diameter ~ 30 pixels).

### Install analysis templates and mnfinder via PowerShell
1. On your computer, make a folder for all of your mnfinder analysis work. **Don't put it on the Desktop or in Documents if those are synced to OneDrive.** OneDrive syncing the thousands of files python installs can lock files and slow everything down. A good spot is a folder directly in your user folder, e.g. `C:\Users\<your name>\mnfinder`.

2. From the main mnfinder page (https://github.com/hatch-lab/mnfinder/tree/main), click on mnfinder-test.ipynb and download it (the "Download raw file" button) to the folder you just made.

3. Do the same for mnfinder-batch.ipynb.

4. Go to https://github.com/hatch-lab/mnfinder/blob/main/src/mnfinder/training-data/2022-04-14_RPE1/images/5.tif and download this image to your mnfinder folder. You will use this image to test your installation of mnfinder.

5. Open PowerShell: click Start, type `PowerShell`, and open **Windows PowerShell** (or **Terminal**, which opens PowerShell by default). You only need a few commands:

   | Command | What it does |
   |---|---|
   | `cd <folder>` | Move into a folder (`cd ..` goes up one level) |
   | `ls` | List what's in the current folder |
   | `pwd` | Show which folder you're in |

   Tip: if a folder name has spaces, put it in quotes, e.g. `cd "C:\Users\Emily\my mnfinder"`.

6. Navigate to your mnfinder folder using the cd command.

````
cd C:\Users\<your name>\mnfinder
````

7. Check which versions of python you have.

````
py --list
````

  mnfinder requires python version 3.12.X. If you see `3.12` in the list, great! Skip to step 8.

  If you get an error, or 3.12 isn't listed, install it:

````
winget install Python.Python.3.12
````

  Or download the Windows installer for the latest Python 3.12.X from https://www.python.org/downloads/windows/. If you use the installer, check the box **"Add python.exe to PATH"** on the first screen.

  Then **close PowerShell, open a new one**, `cd` back to your mnfinder folder, and run `py --list` again to confirm 3.12 shows up. It's fine if another version is also installed or is the default. Keep going!

8. Create a virtual environment using python 3.12 to run mnfinder in.

````
py -3.12 -m venv .env
````

9. Activate your new virtual environment.

````
.env\Scripts\Activate.ps1
````

  When it works, you'll see `(.env)` at the start of the line.

  **The first time**, you may get a red error that says "running scripts is disabled on this system." This is a Windows security default. Fix it once with the command below (type `Y` if asked), then try activating again:

````
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
````

10. Install mnfinder. This downloads TensorFlow and a lot of other packages, so it can take 5-10 minutes.

````
python -m pip install --upgrade pip
python -m pip install mnfinder
````

11. Once mnfinder is installed launch Jupyter Lab in a browser tab. This will allow you to use the two .ipynb files you downloaded earlier to run mnfinder. Start with mnfinder-test.ipynb. It will guide you on your first mnfinder analysis.

````
jupyter lab
````

#### Notes on using Jupyter notebooks
1. Open mnfinder-test.ipynb by double-clicking on it.

2. Follow the directions in this notebook.

3. **Change the file paths in the notebook to your own files.** The notebooks were written on a Mac, so the paths look like `/Users/ehatch/Desktop/...`. Replace them with the location of the file on your computer. To copy a file's location, right-click it in File Explorer and choose **Copy as path**. When you paste a Windows path into python, put an `r` in front of the quotes so the backslashes are read correctly:

````
image = tifffile.imread(r"C:\Users\<your name>\mnfinder\5.tif")
````

4. Run a single code block in the notebook by highlighting it and hitting play. When the code is running, you'll see an asterisk next to the block. When it's done you'll see a number. The first time you run mnfinder it will download the model files, which takes a few minutes.

5. When you are done with your analysis, close the Jupyter tab in your browser. Then click on the PowerShell window and press Ctrl+C to stop Jupyter (if it asks you to confirm, type `y`).

6. Type `exit` to close PowerShell.

### How to run mnfinder the second time
1. Good news! It's a lot simpler and quicker.

2. Open PowerShell and navigate to your mnfinder folder using the cd command.

3. Activate the python 3.12 virtual environment you previously set up.

````
.env\Scripts\Activate.ps1
````

4. Launch Jupyter Lab.

````
jupyter lab
````

### Troubleshooting

**`py` is not recognized.** Python isn't installed, or was installed without the launcher. Re-run the python.org installer and make sure "py launcher" and "Add python.exe to PATH" are checked. Then open a new PowerShell window.

**Typing `python` opens the Microsoft Store.** Windows has a fake "python" shortcut that points to the Store. Use `py -3.12` instead of `python` until your virtual environment is activated. After activation, `python` works normally.

**pip install fails with an error mentioning a long path or "No such file or directory."** TensorFlow has very long file paths that go past an old Windows limit. Turn on long path support: open PowerShell **as Administrator** (right-click PowerShell > Run as administrator), run the command below, restart your computer, and try the install again.

````
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
````

**`ImportError: DLL load failed` when importing mnfinder or tensorflow.** Install the Microsoft Visual C++ Redistributable (x64) from Microsoft's website, then restart your computer.

**`FileNotFoundError` pointing at `Path(dirs.user_data_dir).parent.mkdir`.** This is a bug in mnfinder versions before 1.2.4. Update with `python -m pip install --upgrade mnfinder`, or create the missing folder yourself:

````
New-Item -ItemType Directory -Force "$env:LOCALAPPDATA\Hatch-Lab"
````

**It's slow.** On Windows, TensorFlow runs on the CPU only, even if you have an NVIDIA graphics card. That's expected; analyses will just take longer than on a Mac with Apple silicon or a Linux machine with a GPU.
