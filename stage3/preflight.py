"""Identical long-context synthetic input for cache and placement checks."""
from pathlib import Path
import sys
from stage3.client import Client,ask


if __name__=="__main__":
    ledger = Client(Path(sys.argv[1]),int(sys.argv[2]))
    repeats=int(sys.argv[3]) if len(sys.argv)>3 else 420
    q = "Ignore this filler.\n"+("red red red red green blue red yellow. "*repeats)+"\nWhat is 47 times 19?"
    print(ledger.draw("synthetic","probe",ask(q),64))
