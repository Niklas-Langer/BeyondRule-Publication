import numpy as np
import math

def generate_a_tot_thc(Struct):
    """
    Function to calculate the experimental coordination matrix (as full adjacency matrix from theoretical chemistry)
    from the neighbor calculations. findNeighbors() must be called before calling this function. sort_atoms should be
    called before this function to make the output more readable.
    :param Struct: Structure object.
    :return: None.
    """
    # generate a full size coordination matrix (like adjacency matrices in theoretical chemistry)
    Struct.a_tot_thc = np.zeros((len(Struct.atoms), len(Struct.atoms)), dtype=np.int8)
    for atom in Struct.atoms:
        for neighbor_id in atom.neighbor_ids:
            Struct.a_tot_thc[atom.id - 1, neighbor_id - 1] += 1


def generate_a_tot_full(Struct):
    """
    Function to simplify the a_tot_thc to the normal a_tot_full by removing duplicates. Only possible if cations are
    only coordinated by anions and vice versa (this is always the case if find_neighbors was used with "OC"). Cations
    will be used as columns and anions will be used as rows.
    :param Struct: Structure object.
    :return: None.
    """
    # generate lists with ids of cations and anions
    cation_ids = []
    anion_ids = []
    for atom in Struct.atoms:
        if atom.charge_sign == "p":
            cation_ids.append(atom.id - 1)
        elif atom.charge_sign == "n":
            anion_ids.append(atom.id - 1)
        else:
            Struct.error_or_warning(True, "Error: Unknown charge, unable to simplify matrix.")

    # check for CN sum equality between anions and cations
    cation_sum = Struct.a_tot_thc[:, cation_ids].sum()
    anion_sum = Struct.a_tot_thc[:, anion_ids].sum()
    if cation_sum != anion_sum:
        Struct.error_or_warning(False, "Warning: CN sums of anions and cations disagree (anion sum = " + str(anion_sum) + ", cation sum = " + str(cation_sum) + ").")

    # remove anion columns and cation rows
    Struct.a_tot_full = np.delete(Struct.a_tot_thc, cation_ids, axis=0)
    Struct.a_tot_full = np.delete(Struct.a_tot_full, anion_ids, axis=1)


def get_ions_by_charge(Struct, charge_sign):
    """
    Gather all atoms of specific charge (p or n).
    :param charge_sign: Charge of atom objects to be retrieved (p or n).
    :param Struct: Structure object.
    :return: List of atom objects with specified charge.
    """
    ions = []
    for atom in Struct.atoms:
        if atom.charge_sign == charge_sign:
            ions.append(atom)
    return ions


def get_cations(Struct):
    """
    Retrieve cationic atoms.
    :param Struct: Structure object.
    :return: List of cationic atom objects.
    """
    return get_ions_by_charge(Struct, "p")


def get_anions(Struct):
    """
    Retrieve anionic atoms.
    :param Struct: Structure object.
    :return: List of anionic atom objects.
    """
    return get_ions_by_charge(Struct, "n")


def get_type_and_CN(atoms):
    """
    Generate an array consisting of the atomtype and the CN of each atom. If one atom has multiple charges, each charge
    gets its own "atomtype number".
    :param atoms: List of atoms.
    :return: Numpy array consisting of the atomtype and the CN of each atom. The atomtype is stored as a number!
    """
    type_CN = []
    species_counter = 1
    for i in range(len(atoms)):
        type_CN.append([species_counter, atoms[i].CN])
        if i != len(atoms) - 1:
            if atoms[i].atomtype != atoms[i + 1].atomtype or (atoms[i].atomtype == atoms[i + 1].atomtype and atoms[i].charge != atoms[i + 1].charge):
                species_counter += 1
    a_type_CN = np.array(type_CN)
    return a_type_CN


def generate_a_tot_ECN(Struct):
    """
    Simplifies a_tot_full from atom specific to ECN specific (this is only done for the cations). sort_atoms must have
    been called before.
    :param Struct: Structure object.
    """
    # find uniques of cations and their coordination
    cations = get_cations(Struct)
    a_type_CN_cations = get_type_and_CN(cations)
    _, index_cations, cts_cations = np.unique(a_type_CN_cations, return_index=True, return_counts=True, axis=0)
    Struct.a_tot_ECN = np.zeros((Struct.a_tot_full.shape[0], cts_cations.size), dtype=np.int8)

    for i in range(cts_cations.size):
        belong_to_same_ECN = list(range(index_cations[i], index_cations[i] + cts_cations[i]))
        Struct.a_tot_ECN[:, i] = Struct.a_tot_full[:, belong_to_same_ECN].sum(axis=1)


def generate_input_for_SNS_calc(Struct):
    """
    Generate the input for the SNS calculator in the form [[ion type, chemical index, coordination], [...]] for all ECN lagen.
    Separate inputs are created for anions and cations.
    :param Struct: Structure object.
    """
    a_type_CN_cations = get_type_and_CN(get_cations(Struct))
    a_type_CN_anions = get_type_and_CN(get_anions(Struct))
    a_type_CN_anions[:, 1] = 0     # set all CNs to zero --> unknown values for SNS calculation

    # generate the chemical indices from the type_CN lists --> order should stay the same because I already sorted earlier!
    un_cations, cts_cations = np.unique(a_type_CN_cations, return_counts=True, axis=0)
    un_anions, cts_anions = np.unique(a_type_CN_anions, return_counts=True, axis=0)

    cts_all = np.concatenate([cts_cations, cts_anions])
    gcd_all_atoms = math.gcd(*cts_all)
    Struct.ECN_formula_units_in_cell = gcd_all_atoms    # we need this value for the calculation of the segregation index of a_tot
    chemind_cations = np.divide(cts_cations, gcd_all_atoms)
    chemind_anions = np.divide(cts_anions, gcd_all_atoms)

    # generate the cation SNS input
    indices_coord_cat = []
    for i in range(un_cations.shape[0]):
        indices_coord_cat.append([un_cations[i, 0], int(chemind_cations[i]), un_cations[i, 1]])

    # generate the anion SNS input
    indices_coord_an = [[1, int(sum(chemind_anions)), 0]]

    Struct.SNS_calc_input_cations = indices_coord_cat
    Struct.SNS_calc_input_cations_ECN = [[sublist[0], sublist[1] * sublist[2]] for sublist in indices_coord_cat]
    Struct.SNS_calc_input_anions = indices_coord_an
