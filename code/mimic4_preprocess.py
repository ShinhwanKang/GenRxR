from xml.dom.pulldom import ErrorHandler
import pandas as pd
import dill
import numpy as np
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import BRICS

def read_csv_file(path):
    return pd.read_csv(path, header=0, names=[column.upper() for column in pd.read_csv(path, nrows=1).columns])
    
##### process medications #####
# load med data
def med_process(med_file):
    med_pd = pd.read_csv(med_file, header=0, dtype={"NDC": "category", "GSN": "category"},
                         names=[column.upper() for column in pd.read_csv(med_file, nrows=0).columns])
    # med_pd = med_pd[med_pd['DRUG_TYPE'] == 'MAIN']
    med_pd = med_pd[['SUBJECT_ID', 'HADM_ID', 'DRUG', 'NDC']]

    med_pd.drop(index=med_pd[med_pd["NDC"] == "0"].index, axis=0, inplace=True)
    med_pd.ffill(inplace=True)     
    med_pd.dropna(inplace=True)
    med_pd.drop_duplicates(inplace=True)
    med_pd.sort_values(by=["SUBJECT_ID", "HADM_ID"], inplace=True)
    med_pd = med_pd.reset_index(drop=True)

    med_pd = med_pd.drop_duplicates()
    med_pd = med_pd.reset_index(drop=True)

    return med_pd

# ATC3-to-drugname
def ATC3toDrug(med_pd):
    atc3toDrugDict = {}
    for atc3, drugname in med_pd[["ATC3", "DRUG"]].values:
        if atc3 in atc3toDrugDict:
            atc3toDrugDict[atc3].add(drugname)
        else:
            atc3toDrugDict[atc3] = set(drugname)

    return atc3toDrugDict


def atc3toSMILES(ATC3toDrugDict, druginfo):
    drug2smiles = {}
    atc3tosmiles = {}
    for drugname, smiles in druginfo[["name", "moldb_smiles"]].values:
        if type(smiles) == type("a"):
            drug2smiles[drugname] = smiles
    for atc3, drug in ATC3toDrugDict.items():
        temp = []
        for d in drug:
            try:
                temp.append(drug2smiles[d])
            except:
                pass
        if len(temp) > 0:
            atc3tosmiles[atc3] = temp[:3]

    return atc3tosmiles


# medication mapping
def codeMapping2atc4(med_pd):
    with open(ndc2RXCUI_file, "r") as f:
        ndc2RXCUI = eval(f.read())
    med_pd["RXCUI"] = med_pd["NDC"].map(ndc2RXCUI)
    med_pd.dropna(inplace=True)

    RXCUI2atc4 = pd.read_csv(RXCUI2atc4_file)
    RXCUI2atc4 = RXCUI2atc4.drop(columns=["YEAR", "MONTH", "NDC"])
    RXCUI2atc4.drop_duplicates(subset=["RXCUI"], inplace=True)
    med_pd.drop(index=med_pd[med_pd["RXCUI"].isin([""])].index, axis=0, inplace=True)

    med_pd["RXCUI"] = med_pd["RXCUI"].astype("int64")
    med_pd = med_pd.reset_index(drop=True)
    med_pd = med_pd.merge(RXCUI2atc4, on=["RXCUI"])
    med_pd.drop(columns=["NDC", "RXCUI"], inplace=True)
    med_pd["ATC4"] = med_pd["ATC4"].map(lambda x: x[:4])
    med_pd = med_pd.rename(columns={"ATC4": "ATC3"})
    med_pd = med_pd.drop_duplicates()
    med_pd = med_pd.reset_index(drop=True)
    return med_pd


# visit >= 2
def process_visit_lg2(med_pd):
    a = (
        med_pd[["SUBJECT_ID", "HADM_ID"]]
        .groupby(by="SUBJECT_ID")["HADM_ID"]
        .unique()
        .reset_index()
    )
    a["HADM_ID_Len"] = a["HADM_ID"].map(lambda x: len(x))
    a = a[a["HADM_ID_Len"] > 1]
    return a


# most common medications
def filter_300_most_med(med_pd):
    med_count = (
        med_pd.groupby(by=["ATC3"])
        .size()
        .reset_index()
        .rename(columns={0: "count"})
        .sort_values(by=["count"], ascending=False)
        .reset_index(drop=True)
    )
    med_pd = med_pd[med_pd["ATC3"].isin(med_count.loc[:299, "ATC3"])]

    return med_pd.reset_index(drop=True)


##### process diagnosis #####
def diag_process(diag_file):
    def filter_2000_most_diag(diag_pd):
        diag_count = (
            diag_pd.groupby(by=["ICD_CODE_VERSION"])
            .size()
            .reset_index()
            .rename(columns={0: "count"})
            .sort_values(by=["count"], ascending=False)
            .reset_index(drop=True)
        )
        diag_pd = diag_pd[diag_pd["ICD_CODE_VERSION"].isin(diag_count.loc[:1999, "ICD_CODE_VERSION"])]

        return diag_pd.reset_index(drop=True)
    
    # add for adding title
    def append_title(file_path, diag_pd):
        ## columns: ICD_CODE,ICD_VERSION,LONG_TITLE
        diag_dict = read_csv_file(file_path)
        diag_dict['ICD_CODE_VERSION'] = diag_dict['ICD_CODE']+'_'+diag_dict['ICD_VERSION'].map(str)
        # diag_dict['ICD_CODE_VERSION'] = diag_dict['ICD_CODE']
        diag_dict.drop(columns=['ICD_CODE', 'ICD_VERSION'], inplace=True)
        diag_pd = diag_pd.merge(diag_dict, on='ICD_CODE_VERSION')
        return diag_pd

    diag_pd = read_csv_file(diag_file)
    diag_pd.dropna(inplace=True)
    diag_pd.sort_values(by=['SUBJECT_ID','HADM_ID', 'SEQ_NUM'], inplace=True)
    diag_pd['ICD_CODE_VERSION'] = diag_pd['ICD_CODE']+'_'+diag_pd['ICD_VERSION'].map(str)
    # diag_pd['ICD_CODE_VERSION'] = diag_pd['ICD_CODE']
    diag_pd.drop(columns=['SEQ_NUM', 'ICD_CODE', 'ICD_VERSION'],inplace=True)
    diag_pd.drop_duplicates(inplace=True)
    diag_pd = diag_pd.reset_index(drop=True)

    diag_pd = filter_2000_most_diag(diag_pd)

    # Add text
    diag_pd = append_title(f"{MIMIC_PATH}/d_icd_diagnoses.csv", diag_pd)
    diag_pd = diag_pd.rename(columns={'LONG_TITLE':'ICD_TEXT'})

    # first, get the number of unique subject_id
    num_subject_id = len(diag_pd["SUBJECT_ID"].unique())
    # second, select the first 10% of the patients
    diag_pd = diag_pd[diag_pd["SUBJECT_ID"].isin(diag_pd["SUBJECT_ID"].unique()[: int(num_subject_id * 0.1)])]

    return diag_pd


##### process procedure #####
def procedure_process(procedure_file):
    def append_title_(dict_file, pro_pd):
        ## columns: ICD_CODE,ICD_VERSION,LONG_TITLE
        pro_dict = read_csv_file(dict_file)
        pro_dict['ICD_CODE_VERSION'] = pro_dict['ICD_CODE']+'_'+pro_dict['ICD_VERSION'].map(str)
        # pro_dict['ICD_CODE_VERSION'] = pro_dict['ICD_CODE']
        pro_dict.drop(columns=['ICD_CODE', 'ICD_VERSION'], inplace=True)
        pro_pd = pro_pd.merge(pro_dict, on='ICD_CODE_VERSION')
        return pro_pd

    ## columns: SUBJECT_ID   HADM_ID  SEQ_NUM   CHARTDATE ICD_CODE  ICD_VERSION
    pro_pd = read_csv_file(procedure_file)
    pro_pd.dropna(inplace=True)
    pro_pd.sort_values(by=['SUBJECT_ID', 'HADM_ID', 'SEQ_NUM'], inplace=True)
    pro_pd['ICD_CODE_VERSION'] = pro_pd['ICD_CODE']+'_'+pro_pd['ICD_VERSION'].map(str)
    # pro_pd['ICD_CODE_VERSION'] = pro_pd['ICD_CODE']
    pro_pd.drop(columns=['SEQ_NUM', 'CHARTDATE', 'ICD_CODE', 'ICD_VERSION'], inplace=True)
    pro_pd.drop_duplicates(inplace=True)
    pro_pd.reset_index(drop=True, inplace=True)

    pro_pd = append_title_(f"{MIMIC_PATH}/d_icd_procedures.csv", pro_pd)
    pro_pd = pro_pd.rename(columns={'LONG_TITLE':'PRO_TEXT', 'ICD_CODE_VERSION':'PRO_CODE_VERSION'})

    return pro_pd


###### combine three tables #####
def combine_process(med_pd, diag_pd, pro_pd):

    med_pd_key = med_pd[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
    diag_pd_key = diag_pd[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
    pro_pd_key = pro_pd[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()

    combined_key = med_pd_key.merge(
        diag_pd_key, on=["SUBJECT_ID", "HADM_ID"], how="inner"
    )
    combined_key = combined_key.merge(
        pro_pd_key, on=["SUBJECT_ID", "HADM_ID"], how="inner"
    )

    diag_pd = diag_pd.merge(combined_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    med_pd = med_pd.merge(combined_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    pro_pd = pro_pd.merge(combined_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")

    # flatten and merge
    diag_pd0 = diag_pd.groupby(by=['SUBJECT_ID','HADM_ID'])['ICD_CODE_VERSION'].unique().reset_index()
    diag_pd = diag_pd0.merge(diag_pd.groupby(by=['SUBJECT_ID','HADM_ID'])['ICD_TEXT'].unique().reset_index(), on=['SUBJECT_ID', 'HADM_ID'], how='inner')
    med_pd = med_pd.groupby(by=["SUBJECT_ID", "HADM_ID"])["ATC3"].unique().reset_index()
    pro_pd0 = pro_pd.groupby(by=['SUBJECT_ID','HADM_ID'])['PRO_CODE_VERSION'].unique().reset_index()
    pro_pd = pro_pd0.merge(pro_pd.groupby(by=['SUBJECT_ID','HADM_ID'])['PRO_TEXT'].unique().reset_index(), on=['SUBJECT_ID', 'HADM_ID'], how='inner')

    med_pd["ATC3"] = med_pd["ATC3"].map(lambda x: list(x))
    pro_pd["PRO_CODE_VERSION"] = pro_pd["PRO_CODE_VERSION"].map(lambda x: list(x))

    diag_pd['ICD_TEXT'] = diag_pd['ICD_TEXT'].map(lambda x: list(x))
    pro_pd['PRO_TEXT'] = pro_pd['PRO_TEXT'].map(lambda x: list(x))

    data = diag_pd.merge(med_pd, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    data = data.merge(pro_pd, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    data["ATC3_num"] = data["ATC3"].map(lambda x: len(x))

    return data

def statistics(data):
    print("#patients ", data["SUBJECT_ID"].unique().shape)
    print("#clinical events ", len(data))

    diag = data["ICD_TEXT"].values
    med = data["ATC3"].values
    pro = data["PRO_TEXT"].values

    unique_diag = set([j for i in diag for j in list(i)])
    unique_med = set([j for i in med for j in list(i)])
    unique_pro = set([j for i in pro for j in list(i)])

    print("#diagnosis ", len(unique_diag))
    print("#med ", len(unique_med))
    print("#procedure", len(unique_pro))

    (
        avg_diag,
        avg_med,
        avg_pro,
        max_diag,
        max_med,
        max_pro,
        cnt,
        max_visit,
        avg_visit,
    ) = [0 for i in range(9)]

    for subject_id in data["SUBJECT_ID"].unique():
        item_data = data[data["SUBJECT_ID"] == subject_id]
        x, y, z = [], [], []
        visit_cnt = 0
        for index, row in item_data.iterrows():
            visit_cnt += 1
            cnt += 1
            x.extend(list(row["ICD_TEXT"]))
            y.extend(list(row["ATC3"]))
            z.extend(list(row["PRO_TEXT"]))
        x, y, z = set(x), set(y), set(z)
        avg_diag += len(x)
        avg_med += len(y)
        avg_pro += len(z)
        avg_visit += visit_cnt
        if len(x) > max_diag:
            max_diag = len(x)
        if len(y) > max_med:
            max_med = len(y)
        if len(z) > max_pro:
            max_pro = len(z)
        if visit_cnt > max_visit:
            max_visit = visit_cnt

    print("#avg of diagnoses ", avg_diag / cnt)
    print("#avg of medicines ", avg_med / cnt)
    print("#avg of procedures ", avg_pro / cnt)
    print("#avg of vists ", avg_visit / len(data["SUBJECT_ID"].unique()))

    print("#max of diagnoses ", max_diag)
    print("#max of medicines ", max_med)
    print("#max of procedures ", max_pro)
    print("#max of visit ", max_visit)


##### indexing file and final record
class Voc(object):
    def __init__(self):
        self.idx2text = {}
        self.text2idx = {}
        
    def add_sentence(self, text_list):
        for text in text_list:
            if text not in self.text2idx:
                self.idx2text[len(self.text2idx)] = text
                self.text2idx[text] = len(self.text2idx) 
                
# create voc set
def create_str_token_mapping(df, save_path):
    diag_voc = Voc()
    med_voc = Voc()
    pro_voc = Voc()

    for index, row in df.iterrows():
        diag_voc.add_sentence(row["ICD_TEXT"])
        med_voc.add_sentence(row["ATC3"])
        pro_voc.add_sentence(row["PRO_TEXT"])
    
    dill.dump(
        obj={"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": pro_voc},
        file=open(save_path, "wb"),
    )
    return diag_voc, med_voc, pro_voc

##### indexing file and final record
class ID_based_Voc(object):
    def __init__(self):
        self.idx2word = {}
        self.word2idx = {}

    def add_sentence(self, sentence):
        for word in sentence:
            if word not in self.word2idx:
                self.idx2word[len(self.word2idx)] = word
                self.word2idx[word] = len(self.word2idx)

# create voc set
def create_str_token_mapping_id_based(df, save_path = None):
    diag_voc = ID_based_Voc()
    med_voc = ID_based_Voc()
    pro_voc = ID_based_Voc()

    for index, row in df.iterrows():
        diag_voc.add_sentence(row["ICD_CODE_VERSION"])
        med_voc.add_sentence(row["ATC3"])
        pro_voc.add_sentence(row["PRO_CODE_VERSION"])

    if save_path is not None:
        dill.dump(
            obj={"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": pro_voc},
            file=open(save_path, "wb"),
        )
    return diag_voc, med_voc, pro_voc

# create final records
def create_patient_record(df, diag_voc, med_voc, pro_voc):
    records = []  # (patient, code_kind:3, codes)  code_kind:diag, proc, med
    for subject_id in df["SUBJECT_ID"].unique():
        item_df = df[df["SUBJECT_ID"] == subject_id]
        patient = []
        for index, row in item_df.iterrows():
            admission = []
            admission.append([diag_voc.text2idx[i] for i in row["ICD_TEXT"]])
            admission.append([pro_voc.text2idx[i] for i in row["PRO_TEXT"]])
            admission.append([med_voc.text2idx[i] for i in row["ATC3"]])
            patient.append(admission)
        records.append(patient)
    dill.dump(obj=records, file=open(ehr_sequence_file, "wb"))
    return records

# get ddi matrix
def get_ddi_matrix(records, med_voc, ddi_file):

    TOPK = 40  # topk drug-drug interaction
    cid2atc_dic = defaultdict(set)
    # med_voc_size = len(med_voc.idx2word)
    med_voc_size = len(med_voc.idx2text)
    med_unique_word = [med_voc.idx2text[i] for i in range(med_voc_size)]
    atc3_atc4_dic = defaultdict(set)
    for item in med_unique_word:
        atc3_atc4_dic[item[:4]].add(item)

    with open(cid2atc6_file, "r") as f:
        for line in f:
            line_ls = line[:-1].split(",")
            cid = line_ls[0]
            atcs = line_ls[1:]
            for atc in atcs:
                if len(atc3_atc4_dic[atc[:4]]) != 0:
                    cid2atc_dic[cid].add(atc[:4])

    # ddi load
    ddi_df = pd.read_csv(ddi_file)
    # fliter sever side effect
    ddi_most_pd = (
        ddi_df.groupby(by=["Polypharmacy Side Effect", "Side Effect Name"])
        .size()
        .reset_index()
        .rename(columns={0: "count"})
        .sort_values(by=["count"], ascending=False)
        .reset_index(drop=True)
    )
    ddi_most_pd = ddi_most_pd.iloc[-TOPK:, :]
    # ddi_most_pd = pd.DataFrame(columns=['Side Effect Name'], data=['as','asd','as'])
    fliter_ddi_df = ddi_df.merge(
        ddi_most_pd[["Side Effect Name"]], how="inner", on=["Side Effect Name"]
    )
    ddi_df = (
        fliter_ddi_df[["STITCH 1", "STITCH 2"]].drop_duplicates().reset_index(drop=True)
    )

    # weighted ehr adj
    ehr_adj = np.zeros((med_voc_size, med_voc_size))
    for patient in records:
        for adm in patient:
            med_set = adm[2]
            for i, med_i in enumerate(med_set):
                for j, med_j in enumerate(med_set):
                    if j <= i:
                        continue
                    ehr_adj[med_i, med_j] = 1
                    ehr_adj[med_j, med_i] = 1
    dill.dump(ehr_adj, open(ehr_adjacency_file, "wb"))

    # ddi adj
    ddi_adj = np.zeros((med_voc_size, med_voc_size))
    for index, row in ddi_df.iterrows():
        # ddi
        cid1 = row["STITCH 1"]
        cid2 = row["STITCH 2"]

        # cid -> atc_level3
        for atc_i in cid2atc_dic[cid1]:
            for atc_j in cid2atc_dic[cid2]:

                # atc_level3 -> atc_level4
                for i in atc3_atc4_dic[atc_i]:
                    for j in atc3_atc4_dic[atc_j]:
                        if med_voc.text2idx[i] != med_voc.text2idx[j]:
                            # ddi_adj[med_voc.word2idx[i], med_voc.word2idx[j]] = 1
                            # ddi_adj[med_voc.word2idx[j], med_voc.word2idx[i]] = 1
                            ddi_adj[med_voc.text2idx[i], med_voc.text2idx[j]] = 1
                            ddi_adj[med_voc.text2idx[j], med_voc.text2idx[i]] = 1
                            
    dill.dump(ddi_adj, open(ddi_adjacency_file, "wb"))

    return ddi_adj

def cal_ddi_rate_score(records, ddi_adj):
    # ddi rate
    all_cnt = 0
    dd_cnt = 0
    for patient in records:
        for adm in patient:
            med_set = adm[2]
            for i, med_i in enumerate(med_set):
                for j, med_j in enumerate(med_set):
                    if j <= i:
                        continue
                    all_cnt += 1
                    if ddi_adj[med_i, med_j] == 1 or ddi_adj[med_j, med_i] == 1:
                        dd_cnt += 1
    ddi_rate_score = dd_cnt / all_cnt if all_cnt > 0 else 0 
    print(f'{ddi_rate_score=}')
    return ddi_rate_score

def get_ddi_mask(atc42SMLES, med_voc):

    # ATC3_List[22] = {0}
    # ATC3_List[25] = {0}
    # ATC3_List[27] = {0}
    fraction = []
    for k, v in med_voc.idx2text.items():
        tempF = set()
        for SMILES in atc42SMLES[v]:
            try:
                m = BRICS.BRICSDecompose(Chem.MolFromSmiles(SMILES))
                for frac in m:
                    tempF.add(frac)
            except:
                pass
        fraction.append(tempF)
    fracSet = []
    for i in fraction:
        fracSet += i
    fracSet = list(set(fracSet))  # set of all segments

    ddi_matrix = np.zeros((len(med_voc.idx2text), len(fracSet)))
    for i, fracList in enumerate(fraction):
        for frac in fracList:
            ddi_matrix[i, fracSet.index(frac)] = 1
    return ddi_matrix, fracSet

import os

ROOT_PATH = ".."  
INPUT_PATH = f"{ROOT_PATH}/raw_data"
MIMIC_PATH = f"{INPUT_PATH}/mimic4"

if __name__ == "__main__":
    # # files can be downloaded from https://mimic.physionet.org/gettingstarted/dbsetup/
    # # please change into your own MIMIC folder
    OUTPUT_PATH = f"{ROOT_PATH}/processed_data/mimic4"

    med_file = f"{MIMIC_PATH}/prescriptions.csv"
    diag_file = f"{MIMIC_PATH}/diagnoses_icd.csv"
    procedure_file = f"{MIMIC_PATH}/procedures_icd.csv"
    
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)

    # input auxiliary files
    RXCUI2atc4_file = f"{INPUT_PATH}/RXCUI2atc4.csv"
    cid2atc6_file = f"{INPUT_PATH}/drug-atc.csv"
    ndc2RXCUI_file = f"{INPUT_PATH}/ndc2RXCUI.txt"
    ddi_file = f"{INPUT_PATH}/drug-DDI.csv"
    drugbankinfo = f"{INPUT_PATH}/drugbank_drugs_info.csv"

    # output files
    ddi_adjacency_file = f"{OUTPUT_PATH}/ddi_A_final.pkl"
    ehr_adjacency_file = f"{OUTPUT_PATH}/ehr_adj_final.pkl"
    ehr_sequence_file = f"{OUTPUT_PATH}/records_final.pkl"

    vocabulary_file = f"{OUTPUT_PATH}/voc_final.pkl"
    id_based_vocabulary_file = f"{OUTPUT_PATH}/id_based_voc_final.pkl"

    ddi_mask_H_file = f"{OUTPUT_PATH}/ddi_mask_H.pkl"
    atc3toSMILES_file = f"{OUTPUT_PATH}/atc3toSMILES.pkl"

    # for med
    med_pd = med_process(med_file)
    med_pd_lg2 = process_visit_lg2(med_pd).reset_index(drop=True)
    med_pd = med_pd.merge(
        med_pd_lg2[["SUBJECT_ID"]], on="SUBJECT_ID", how="inner"
    ).reset_index(drop=True)

    med_pd = codeMapping2atc4(med_pd)
    med_pd = filter_300_most_med(med_pd)

    # med to SMILES mapping
    atc3toDrug = ATC3toDrug(med_pd)
    druginfo = pd.read_csv(drugbankinfo, low_memory=False)
    atc3toSMILES = atc3toSMILES(atc3toDrug, druginfo)
    dill.dump(atc3toSMILES, open(atc3toSMILES_file, "wb"))
    med_pd = med_pd[med_pd.ATC3.isin(atc3toSMILES.keys())]
    print("complete medication processing")

    # for diagnosis
    diag_pd = diag_process(diag_file)
    print("complete diagnosis processing")

    # for procedure
    pro_pd = procedure_process(procedure_file)
    # pro_pd = filter_1000_most_pro(pro_pd)
    print("complete procedure processing")

    # combine
    data = combine_process(med_pd, diag_pd, pro_pd)
    statistics(data)
    dill.dump(data, open(f"{OUTPUT_PATH}/records_table.pkl",'wb'))
    print("save table data and complete combining")

    # create vocab
    diag_voc, med_voc, pro_voc = create_str_token_mapping(data, vocabulary_file)
    print("obtain voc")

    # create ehr sequence data
    records = create_patient_record(data, diag_voc, med_voc, pro_voc)
    print("obtain ehr sequence data")

    # create ddi adj matrix
    ddi_adj = get_ddi_matrix(records, med_voc, ddi_file)
    print("obtain ddi adj matrix")

    cal_ddi_rate_score(records, ddi_adj)

    # get ddi_mask_H
    ddi_mask_H, fracSet = get_ddi_mask(atc3toSMILES, med_voc)
    dill.dump(ddi_mask_H, open(ddi_mask_H_file, "wb"))