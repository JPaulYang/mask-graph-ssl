import pandas as pd
import rdkit
from tqdm import tqdm
from motif.mol_tree import MolTree
from pathlib import Path
from rdkit import Chem

lg = rdkit.RDLogger.logger()
lg.setLevel(rdkit.RDLogger.CRITICAL)

motif_set = set()
counts = {}
smiles_column = 'smiles'
print("Start processing")

input_path = "dataset/pkis/raw/pkis.csv"
df = pd.read_csv(input_path, sep=',', dtype='str')
smiles_list = df['smiles'].to_list()

for smiles in tqdm(smiles_list, desc="Creating motif vocabulary"):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("None happened")
        continue
    mol = MolTree(smiles)
    for c in mol.nodes:
        motif_set.add(c.smiles)
        counts[c.smiles] = counts.get(c.smiles, 0) + 1

print("Preprocessing Completed!")

motif_list = list(motif_set)

vocab_dir = Path("./dataset/pkis/vocab")
vocab_dir.mkdir(parents=True,  exist_ok=True)
# motifs_df = pd.DataFrame(list(counts.items()), columns=['Motif', 'Frequency'])
with open(vocab_dir/'motif_vocab.txt', 'w') as file:
    for c in motif_list:
        file.write(c)
        file.write('\n')