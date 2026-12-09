NOTE FOR THIS REPOSITORY
------------------------
This file is the Filter test's own README, written when it was a stand-alone program started by "Filter test.bat".  Here it is started by "6 Filter test.bat" (window) or
"6b Filter test (no window).bat" (src\filter_test_cli.py), and the Python and PyTorch are the ones "1 Setup.bat" put in .venv.  So the paragraphs below about OpenPara's Python, about
OpenPara's PyTorch and about downloading PyTorch into a "packages" folder do not apply; the rest (what it does, what it makes, things to know) does.  The "results" and "work" folders are
made next to the .bat files, not next to the program.

FILTER TEST
===========

The question: if a Speck is trained only on the pictures that a Speck itself gets right, is the result a better network than one trained on random pictures?

Double-click "Filter test.bat".  Choose the dataset, set the maximum error, press Run.


WHAT TO DO
----------
1. "Use a dataset zip..." and pick the Annotator's dataset zip (Annotator (Updated Lidar) - Full Dataset.zip).  Or "Use an Annotator project..." and pick the .annotator folder.
   You can also drop either on the window.  The dataset is READ WHERE IT IS: nothing is unzipped and nothing is copied (12 GB stays 12 GB).
2. Set "Maximum error" (26 % to start).  A picture is good when its own error is at or under this: the median, over the picture's LiDAR dots, of how far off the network was
   (the number the Trainer's Correct dots window calls "% off").
3. Press Run.  The Progress screen shows each network and, after the first one, the time left.  The Result screen fills in when it is done.

"Trial run" uses one picture in 20 and small networks, to see that everything works on your data in a few minutes.  Its networks are barely trained, so few pictures
will be under 26 %: raise the maximum error (60 % or more) for a trial.

"Stop" ends the run.  Every network that was finished is kept (the "work" folder), so pressing Run again with the same settings goes on from there.  Changing the maximum error does not
throw the kept networks away: round 1 does not depend on it.

"More settings" has the rest (folds, rounds, repeats, pictures per network, epochs, the size of the test group, the seed, and the Python that has PyTorch).  The defaults are the Trainer's
Speck run: epochs 50, batch 8, picture width 320, learning rate 0.002, aggressive weight decay, 64 distance ranges, softness 10 %, weights from the dots.


WHAT IT DOES
------------
1. A few WHOLE recordings (15 % of the pictures) are set aside as the TEST GROUP.  Nothing is trained on them or filtered with them.
2. The other recordings are dealt into 5 FOLDS (whole recordings, so about equal in pictures).
3. For each fold, a brand new Speck is trained on the pictures of the OTHER folds, then it grades every picture of the fold it never saw.  So no picture is ever graded by a network that
   saw its recording.
4. The pictures at or under the maximum error are the GOOD SET.  Round 2 trains each fold's network on the good pictures of the other folds and grades again; the set grows, and the rounds
   stop when fewer than 1 % of it changes (or after the number of rounds in More settings).
5. The good set is split by whole recordings into good training (80 %) and good validation (20 %), and written to results\<run>\good_dataset as a dataset the Trainer can import
   (Import corrected data...).  Untick "Write the good set as a dataset" to skip it (it takes as much disk as the good pictures).
6. THE CHECK: two networks of the same size are trained, A on random pictures and B on good pictures (the same number of pictures, from the same recordings, the same seed), 3 times,
   and both are scored on the test group.  If B beats A by more than the difference between networks of the same kind, filtering helps.
7. IS IT JUST EASIER?  The summary compares the good pictures with the rest (distance of the dots, number of dots, sharpness, the share of each distance band, the share of good pictures
   in each recording, and how a picture's error goes with those).  Choosing pictures by error leans towards easy pictures (near, sharp, many dots); this shows how much.


WHAT IT MAKES   (results\<date>_max<error>\)
--------------
  summary.txt        the result in words (the Result screen shows this)
  summary.json       the same numbers for other programs
  pictures.csv       every picture: its recording, its error in each round, distance, dots, sharpness, good or not, good training or validation
  good_pictures.csv  the good pictures and which side they are on
  rounds.csv         the rounds: how many good, the median error, how much changed
  log.txt            the Progress screen
  settings.json      the settings of this run
  good_dataset\      the good set, importable in the Trainer
The "work" folder holds the kept networks' jobs and can be deleted when you are done (the next run then starts from the beginning).


WHAT IT NEEDS
-------------
Only OpenPara's own Python (it has PyQt6, numpy, Pillow and pip).  PyTorch it finds by itself, in this order:
  1. OpenPara's own PyTorch, READ where it is (nothing in OpenPara's folders is changed, not even a compiled-file cache): the one the Trainer downloaded (in OpenPara's folder, Trainer\packages;
     it is the GPU build when the computer has an NVIDIA GPU), then the one the Annotator add-on carries (a CPU build).  The first one that works is used at once, so Run is ready in seconds;
     if it has no GPU the program goes on looking for one that has, and switches to it when it turns up (never in the middle of a run).
  2. The PyTorch the program downloaded into its own "packages" folder next to it.
  3. A Python that has PyTorch already (the ones the Trainer looks at: conda and venv folders), or the one you name under More settings (or FILTERTEST_PYTHON); a Python you name is used as it is.
If none of them has PyTorch, the first start downloads it into the "packages" folder (about 0.3 GB to download and 1 GB on disk for the CPU version; about 3 GB and 6 GB when an NVIDIA GPU is found,
which then trains much faster).  The Progress screen shows it; Run stays off until it is done.  After that nothing outside this folder is touched.  If the download fails (not online, say) it says
so and "Get PyTorch again" tries again.  Delete the "packages" folder to remove it.  When only a CPU PyTorch is found and the computer has an NVIDIA GPU, the line under the settings says so and
"Get PyTorch for the GPU" downloads the GPU build.
The first check of a PyTorch that was only just put on the disk can take a few minutes: Windows looks at every one of its files the first time.  The line under the settings says what is going on.
The window: the Python that comes with OpenPara (set FILTERTEST_GUI_PYTHON to use another).
The line under the settings says which Python trains, whose PyTorch it uses, and whether it found a GPU.  Without a GPU it works, but slowly: a whole run on a CPU is not realistic.
The folder "trainer_code" holds copies of the Trainer's network code (version 0.22.1), so the numbers are the Trainer's numbers whatever Trainer you have installed; the only change is that a
picture can be read straight out of the zip (zipsrc.py).


THINGS TO KNOW
--------------
- Round 1 is clean.  In round 2 and later, the networks train on pictures chosen by round 1's networks, some of which had seen the recording being graded, so those grades can be a little too
  kind.  The final check does not depend on this: the test group was never part of any of it.
- The depth images are used as they are in the dataset.  The Trainer's calibration step is not applied here (the zip carries no per-recording calibration).
- Pictures with fewer than 20 LiDAR dots (or a missing file) are not graded.
- The test group is chosen by recording and by the seed, so one run is one draw.  Change the seed (More settings) to see how much the answer moves; the 3 repeats of A and B show the
  difference between networks of the same kind.
- The program has only been run on made-up recordings so far (a flat ground with dots on it, a quarter of the pictures given dots that do not belong to them).  On those, the good set held
  none of the bad pictures.  How long a run takes on 78,902 pictures depends on your GPU; the first network's time gives the estimate.
- "Filter test.bat --selftest" checks the program on a made-up dataset; "python test_filter_test.py" runs the full checks (leaks, zip reading, both dataset kinds, stop and go on, getting PyTorch, the window).
