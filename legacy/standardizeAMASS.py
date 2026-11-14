import os
import pickle
import numpy as np
from collections import defaultdict
from scipy.signal import butter, sosfiltfilt


# MUST BE INTEGERS!!!!!
targetFrameRate = 30 #set to desired framerate, must be lower than initial framerate
targetLength = 30 # No. of secs


targetDirectory =r"C:\Users\ademm\Desktop\BACML\KIT" # set to desired path - relative should work but absolute is a guarantee. Program should search all files so feel free to put multiple downloads into it




def saveIdentityDict(identityDict, filePath="identityDict.pkl"):
    tmp = filePath + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dict(identityDict), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, filePath)

def loadIdentityDict(filePath="identityDict.pkl"):
    if not os.path.exists(filePath):
        empty = defaultdict(list)
        with open(filePath, "wb") as f:
            pickle.dump(dict(empty), f, protocol=pickle.HIGHEST_PROTOCOL)
        return empty

    with open(filePath, "rb") as f:
        return defaultdict(list, pickle.load(f))


def mergeDicts(a, b):
    merged = defaultdict(list)
    for d in (a, b):
        for key, values in d.items():
            merged[key].extend(values)
    return merged

def extractPaths(dirName):

    Paths = [ os.path.join(dirPath, fileName) for dirPath, _, fileNames in os.walk(dirName) for fileName in fileNames if  fileName.endswith(".npz") and "pose" in fileName ]


    return Paths


def sortGender(pathList): #merely for future convinience; not used

    malePaths = []
    femalePaths = []
    neuterPaths = []




    for path in pathList:
        with np.load(path, allow_pickle=True) as f:
            gender = str(f.get("gender").item())
            if gender == "male":
                malePaths.append(path)
            elif gender == "female":
                femalePaths.append(path)
            else:
                neuterPaths.append(path)
    return malePaths, femalePaths, neuterPaths

def loadPath(path):

    with np.load(path, allow_pickle=True) as f:
        return f.get("poses") , f.get("trans"), f.get("betas") , float(f.get("mocap_framerate")), str(f.get("gender").item())



def generateAllWindows(sequence, stride=1): # I
    from scipy.signal import butter, sosfiltfilt

    poses, trans = sequence["poses"], sequence["trans"]
    betas, gender = sequence["betas"], sequence["gender"]
    fs = float(sequence["mocap_framerate"])

    if fs < targetFrameRate:
        return []

    # anti-alias the translation at the native rate (zero-phase Butterworth, 80% of target Nyquist)
    sos = butter(4, 0.8 * targetFrameRate / 2, btype="low", fs=fs, output="sos")
    try:
        trans = sosfiltfilt(sos, trans, axis=0)
    except ValueError:      # clip too short to filter
        pass

    sequenceLength = targetFrameRate * targetLength
    ratio = fs / targetFrameRate                  # native frames per target frame (may be non-integer)
    nPhases = max(1, int(round(ratio)))

    windows = []
    for p in range(nPhases):
        start = p * ratio / nPhases               # phase offset, in native frames
        n = int((len(poses) - 1 - start) / ratio) + 1
        idx = np.round(start + np.arange(n) * ratio).astype(int)
        idx = idx[idx < len(poses)]

        P, T = poses[idx], trans[idx]             # one downsampled copy per phase

        for j in range(0, len(P) - sequenceLength + 1, stride):
            windows.append({
                "poses": P[j:j + sequenceLength],
                "trans": T[j:j + sequenceLength],
                "betas": betas,
                "mocap_framerate": targetFrameRate,
                "gender": gender,
            })
    return windows

def generateSequence(path):

    poses,  trans, betas, mocapFrameRate, gender = loadPath(path)

    sequence = dict([("poses", poses) , ("trans", trans), ("betas" , betas), ("mocap_framerate", mocapFrameRate), ("gender", gender)])
    return sequence


def generateAllSequences(targetDirectory):

    sequences = []

    for path in extractPaths(targetDirectory):
        sequences.append(generateSequence(path))

    return sequences


def identifySequence(identityDict, sequences, decimals = 8): #identifies people based off their betas (body shape). Should therefore catch participants accross datasets

    #betas are the key to the identity dict,  returns an array of all dict in the npz format "poses": poseArray, "trans" : transsArray ... which correspond tot he same person


    for sequence in sequences:

        key = tuple(np.round(sequence.get("betas"), decimals))

        identityDict[key].append(sequence)
    return identityDict


def main():


    global sequenceLength
    global targetDirectory
    global targetFrameRate
    identityDict = loadIdentityDict("identityDict.pkl")




    print("If you would like to edit the sequence length, target framerate, or target directory, please go to the top of the script.\n")

    print("\n Would you like to load a new identityDict (will merge to dict stored at identityDict.pkl) [Y/N]")

    load = ""
    dictpath = ""


    while load != "Y" and load != "N":
        load = input("> ")

    if load == "Y":
        print("\n please paste dict path: \n ")
        dictpath = (input("> "))
        newIdentityDict = loadIdentityDict(dictpath)

        identityDict = mergeDicts(identityDict, newIdentityDict)







    print("\n loading sequences...\n")

    sequences = generateAllSequences(targetDirectory)

    print("\n sequences loaded; identifying sequences...\n")

    identityDict =  identifySequence(identityDict, sequences)

    print("\n sequence identification complete \n")




    print("\n would you like to save the new identity dict? [Y/N]")

    save = ""
    while save != "Y" and save != "N":
        save = input("> ")

        if save == "Y":

            saveIdentityDict(identityDict)
            print("saved identity dict")


    print("process complete")

    return


if __name__ == "__main__":
    main()


