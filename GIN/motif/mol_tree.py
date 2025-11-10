import rdkit
import rdkit.Chem as Chem
import copy
from motif.chemutils import get_clique_mol, tree_decomp, brics_decomp, get_mol, get_smiles, set_atommap, enum_assemble, decode_stereo

def get_slots(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return [(atom.GetSymbol(), atom.GetFormalCharge(), atom.GetTotalNumHs()) for atom in mol.GetAtoms()]

class Vocab(object):

    def __init__(self, smiles_list):
        self.vocab = smiles_list
        self.vmap = {x:i for i,x in enumerate(self.vocab)}
        self.slots = [get_slots(smiles) for smiles in self.vocab]
        
    def get_index(self, smiles):
        return self.vmap[smiles]

    def get_smiles(self, idx):
        return self.vocab[idx]

    def get_slots(self, idx):
        return copy.deepcopy(self.slots[idx])

    def size(self):
        return len(self.vocab)

# has attribute wid and nid:
# nid is identifier for a motif in a molecule and wid is its label in the vocabulary
class MolTreeNode(object):

    def __init__(self, smiles, clique=[]):
        self.smiles = smiles
        self.mol = get_mol(self.smiles)
        #self.mol = cmol

        self.clique = [x for x in clique] #copy
        self.neighbors = []
        
    def add_neighbor(self, nei_node):
        self.neighbors.append(nei_node)

    def recover(self, original_mol):
        clique = []
        clique.extend(self.clique)
        if not self.is_leaf:
            for cidx in self.clique:
                original_mol.GetAtomWithIdx(cidx).SetAtomMapNum(self.nid)

        for nei_node in self.neighbors:
            clique.extend(nei_node.clique)
            if nei_node.is_leaf: #Leaf node, no need to mark 
                continue
            for cidx in nei_node.clique:
                #allow singleton node override the atom mapping
                if cidx not in self.clique or len(nei_node.clique) == 1:
                    atom = original_mol.GetAtomWithIdx(cidx)
                    atom.SetAtomMapNum(nei_node.nid)

        clique = list(set(clique))
        label_mol = get_clique_mol(original_mol, clique)
        self.label = Chem.MolToSmiles(Chem.MolFromSmiles(get_smiles(label_mol)))
        self.label_mol = get_mol(self.label)

        for cidx in clique:
            original_mol.GetAtomWithIdx(cidx).SetAtomMapNum(0)

        return self.label
    
    def assemble(self):
        neighbors = [nei for nei in self.neighbors if nei.mol.GetNumAtoms() > 1]
        neighbors = sorted(neighbors, key=lambda x:x.mol.GetNumAtoms(), reverse=True)
        singletons = [nei for nei in self.neighbors if nei.mol.GetNumAtoms() == 1]
        neighbors = singletons + neighbors

        cands = enum_assemble(self, neighbors)
        if len(cands) > 0:
            self.cands, self.cand_mols, _ = zip(*cands)
            self.cands = list(self.cands)
            self.cand_mols = list(self.cand_mols)
        else:
            self.cands = []
            self.cand_mols = []

class MolTree(object):

    def __init__(self, smiles):
        self.smiles = smiles
        self.mol = get_mol(smiles)
        self.ignore_tree = False

        '''
        #Stereo Generation
        mol = Chem.MolFromSmiles(smiles)
        self.smiles3D = Chem.MolToSmiles(mol, isomericSmiles=True)
        self.smiles2D = Chem.MolToSmiles(mol)
        self.stereo_cands = decode_stereo(self.smiles2D)
        '''

        cliques, edges = brics_decomp(self.mol)
        if len(edges) <= 1:
            cliques, edges = tree_decomp(self.mol)
        self.nodes = []
        root = 0
        for i,c in enumerate(cliques):
            cmol = get_clique_mol(self.mol, c)
            if cmol is None:
                self.ignore_tree = True
                
            node = MolTreeNode(get_smiles(cmol), c)
            self.nodes.append(node)
            if min(c) == 0:
                root = i

        for x,y in edges:
            self.nodes[x].add_neighbor(self.nodes[y])
            self.nodes[y].add_neighbor(self.nodes[x])
        
        if root > 0:
            self.nodes[0],self.nodes[root] = self.nodes[root],self.nodes[0]

        for i,node in enumerate(self.nodes):
            node.nid = i + 1
            if len(node.neighbors) > 1: #Leaf node mol is not marked
                set_atommap(node.mol, node.nid)
            node.is_leaf = (len(node.neighbors) == 1)

    def size(self):
        return len(self.nodes)

    def recover(self):
        for node in self.nodes:
            node.recover(self.mol)

    def assemble(self):
        for node in self.nodes:
            node.assemble()

if __name__ == "__main__":
    #import sys
    import pandas as pd
    import rdkit
    from tqdm import tqdm

    lg = rdkit.RDLogger.logger()
    lg.setLevel(rdkit.RDLogger.CRITICAL)

    motif_set = set()
    counts = {}
    smiles_column = 'smiles'
    print("Start processing")


    # input_path = "./dataset/zinc_standard_agent/raw/zinc_combined_apr_8_2019.csv.gz"
    import torch
    # input_path = "./dataset/zinc_route/raw/smiles.txt"
    

    #######################################################################################
    # input_path = "./datasets/zinc_route_full/raw/mol_reactant_dict_full_route_500k_no_fake.pth"
    # smiles_list = []
    # with open(input_path, 'rb') as f:
    #     mol_reactant_dict = torch.load(f)
    # print(len(mol_reactant_dict.keys()))
    
    # for key in mol_reactant_dict.keys():
    #     smiles_list.append(key)
    #######################################################################################
    
    # input_path = "./datasets/uspto/raw/train_no_labels.csv"
    # df_uspto = pd.read_csv(input_path)
    # product_list = df_uspto['prod_smiles'].to_list()

    # smiles_list = product_list

    # with open(input_path, 'r') as f:
    #     for line in tqdm(f, desc="Reading from smiles file"):
    #         smiles_list_raw.append(line.strip())  
    # # input_df = pd.read_csv(input_path, sep=',', compression='gzip', dtype='str')
    # # smiles_list_raw = list(input_df['smiles'])
    # smiles_list = []
    # for smiles in tqdm(smiles_list_raw, desc="Creating canonical smiles"):
    #     mol = Chem.MolFromSmiles(smiles)
    #     canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    #     smiles_list.append(canonical_smiles)

    input_path = "./dataset/bace/raw/bace.csv"
    df = pd.read_csv(input_path, header=None)
    smiles_list = df['smiles'].to_list()

    # smiles_list = []
    # for smiles in tqdm(smiles_list_raw, desc="Creating canonical smiles"):
    #     mol = Chem.MolFromSmiles(smiles)
    #     canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    #     smiles_list.append(canonical_smiles)

    for smiles in tqdm(smiles_list, desc="Creating motif vocabulary"):
        mol = MolTree(smiles)
        if mol is None:
            print("None happened")
            continue
        for c in mol.nodes:
            motif_set.add(c.smiles)
            counts[c.smiles] = counts.get(c.smiles, 0) + 1

    print("Preprocessing Completed!")

    motif_list = list(motif_set)
    from pathlib import Path

    vocab_dir = Path("./dataset/bace/vocab")
    vocab_dir.mkdir(parents=True,  exist_ok=True)
    # motifs_df = pd.DataFrame(list(counts.items()), columns=['Motif', 'Frequency'])
    with open(vocab_dir/'motif_vocab.txt', 'w') as file:
        for c in motif_list:
            file.write(c)
            file.write('\n')
    # motifs_df.to_csv('./dataset/zinc_standard_agent/vocab/motif_vocab.csv', index=False)

