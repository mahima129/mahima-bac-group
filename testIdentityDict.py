import standardizeAMASS

dictFile = standardizeAMASS.loadIdentityDict(r"C:\Users\ademm\Desktop\BACML\identityDict.pkl")

keys = list(dictFile.keys())

print(len(keys), "identities")

p0s0 = dictFile.get(keys[0])[0].get("betas") #person 0 sequence 0 betas
p1s0 = dictFile.get(keys[1])[0].get("betas") # person 1 sequence 0 betas

print("these should be different \n")
print(*p0s0)
print("\n")
print(*p1s0)