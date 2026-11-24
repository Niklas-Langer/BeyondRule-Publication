import numpy as np
import math
from matrix_generation import get_cations, get_anions, get_type_and_CN
from SNS_calculator import calc_ion_splits

def calc_ECN_multiplicity(Struct):
    """
    Add the ECN-multiplicity property to all atoms in the structure. The multiplicity is obtained as the chemical index
    of each ECN lage.
    :param Struct: Structure object.
    :return: None.
    """
    a_type_CN = get_type_and_CN(Struct.atoms)
    _, cts = np.unique(a_type_CN, return_counts=True, axis=0)
    ECN_multiplicities_list = []
    for i in range(cts.size):
        for j in range(cts[i]):
            ECN_multiplicities_list.append(cts[i])

    for i in range(len(Struct.atoms)):
        Struct.atoms[i].ECN_multiplicity = ECN_multiplicities_list[i]


def calc_regular_formula_units(Struct):
    """
    Calculate the number of regular formula units (element specific) in the unit cell. Only call this function after
    remove_supercell_atoms()!
    :param Struct: Structure object.
    """
    atomtypes = [atom.atomtype for atom in Struct.atoms]
    _, cts_atomtypes = np.unique(atomtypes, return_counts=True)
    Struct.regular_formula_units_in_cell = math.gcd(*cts_atomtypes)


def calc_segregation(Struct, matrix_type):
    """
    Calculate the segregation index by the Beck method.
    :param Struct: Structure object.
    :return: Segregation index as calculated by Beck method using the ECN specific coordination matrices.
    """
    if matrix_type == "tot":
        a = Struct.a_tot_ECN
    elif matrix_type == "num":
        a = Struct.a_num_ECN

    # step 1: calculate the deltas
    col_sums = a.sum(axis=0)
    delta = [x / a.shape[0] for x in col_sums]

    # step 2: calculate the delta^2 + delta^2
    segregation = 0

    for i in range(a.shape[0]):  # iterate over the rows
        for j in range(a.shape[1]):  # iterate over the cols
            segregation = segregation + (a[i, j] - delta[j]) ** 2

    # step 3: Divide by formula units --> since a_num is already simplified it only needs to be divided by the quotient of regular_fu and ECN_fu
    fu_quotient = Struct.regular_formula_units_in_cell / Struct.ECN_formula_units_in_cell

    if matrix_type == "tot":
        segregation = segregation / (Struct.ECN_formula_units_in_cell * fu_quotient)
    elif matrix_type == "num":
        segregation = segregation / fu_quotient

    # step 4: take the square root
    segregation = math.sqrt(segregation)

    return segregation


def get_ECN_property(atoms, property):
    """
    Gather properties of the cations in the ECN matrix. That means split the cations by their atomtype, CN or charge and
    gather the property for each of these types.
    :param property: Name of the atom property to retrieve ("charge", "ECN_multiplicity" or "CN")
    :param atoms: List of atom objects.
    :return: ECN properties of the atom objects.
    """
    atom_property = []
    for i in range(len(atoms)):
        if i == 0:
            atom_property.append(getattr(atoms[i], property))
        elif i > 0:
            if (atoms[i].CN != atoms[i - 1].CN) or (atoms[i].atomtype != atoms[i - 1].atomtype) or (atoms[i].charge != atoms[i - 1].charge):
                atom_property.append(getattr(atoms[i], property))

    return atom_property


def write_ECN_column_dict(Struct):
    """
    Write a dictionary which contains the column index as keys and the cation species, charge, counts and CN for each column.
    """
    cations = get_cations(Struct)
    species_per_col = get_ECN_property(cations, "atomtype")
    charge_per_col = get_ECN_property(cations, "charge")
    cn_per_col =  get_ECN_property(cations, "CN")

    counts_per_col = [sublist[1] for sublist in Struct.SNS_calc_input_cations]

    Struct.ECN_col_dict = dict(zip(list(range(len(species_per_col))), list(zip(species_per_col, charge_per_col, counts_per_col, cn_per_col))))


def write_CN_to_dict(Struct):
    """
    Generate dictionary of elementsymbol and determined CN (and another dictionary containing the atomic site labels)
    which is later written to the datatable.
    :param Struct: Structure object.
    :return: None.
    """
    elementsymbol_list = get_ECN_property(Struct.atoms, "atomtype")
    CN_list = get_ECN_property(Struct.atoms, "CN")
    symbol_CN_dict = {}
    for i in range(len(elementsymbol_list)):
        symbol_CN_dict.setdefault(elementsymbol_list[i], []).append(CN_list[i])     # makes it possible to have multiple CNs for the same ion (multiple values per key as list)

    # to remove duplicate CNs for the same cation
    elementsymbol_list_new = []
    CN_list_new = []
    for elementsymbol, CNs in symbol_CN_dict.items():
        elementsymbol_list_new.append(elementsymbol)
        CN_list_new.append(list(set(CNs)))      # careful: this does not preserve the original order of the CNs

    # create another more extended version of the CN_dict that includes all sitelabels
    sitelabel_CN_dict = {}
    for atom in Struct.atoms:
        sitelabel_CN_dict[atom.site_label] = atom.CN

    Struct.CN_dict_extended = sitelabel_CN_dict


def sum_up_to_imbalance(el_bond_strength, anion_charges):
    """
    Sum up the electrostatic bond strengths to yield the electrostatic imbalance.
    :param el_bond_strength: List of electrostatic bond strengths.
    :param anion_charges: List of anion charges. The order of the charges is important and must be the same as the order
    of the rows for a_tot.
    :return: Electrostatic imbalance.
    """
    imbalance = 0
    for i in range(len(el_bond_strength)):
        imbalance = imbalance + (anion_charges[i] - el_bond_strength[i]) ** 2
    return imbalance


def simplify_imbalance_calculation(el_bond_strength, anion_charges):
    """
    Simplify the calculation of all possible permutations of the anion_charges by finding the gcd() of the el_bond_strength
    and the anion_charges and shortening both lists (their counts) by the smaller gcd().
    :param el_bond_strength: List of electrostatic bond strengths.
    :param anion_charges: List of anion charges. The order of the charges is important and must be the same as the order
    of the rows for a_tot.
    :return: Shortened el_bond_strength and anion_charges lists and the shortening ratio (divisor).
    """
    anion_charges_un, anion_charges_cts = np.unique(anion_charges, return_counts=True)
    el_bond_strength_un, el_bond_strength_cts = np.unique(el_bond_strength, return_counts=True)
    gcd_anion_charges = math.gcd(*anion_charges_cts)
    gcd_el_bond_strength = math.gcd(*el_bond_strength_cts)

    # if gcd are not equal find the gcd of both gcd's and use that as the divisor
    if gcd_anion_charges != gcd_el_bond_strength:
        divisor = math.gcd(gcd_anion_charges, gcd_el_bond_strength)
    else:
        divisor = gcd_anion_charges
    anion_charges_cts = np.divide(anion_charges_cts, divisor)
    el_bond_strength_cts = np.divide(el_bond_strength_cts, divisor)

    anion_charges_new = []
    el_bond_strength_new = []

    for i in range(anion_charges_cts.size):
        for j in range(int(anion_charges_cts[i])):
            anion_charges_new.append(anion_charges_un[i])

    for i in range(el_bond_strength_cts.size):
        for j in range(int(el_bond_strength_cts[i])):
            el_bond_strength_new.append(el_bond_strength_un[i])

    return el_bond_strength_new, anion_charges_new, divisor


def perform_permutation_analysis(list_A, list_B, input_is_already_combination=False):
    """
    Function to find all unique pairings of two multisets (electrostatic bond strengths as column 1/multiset 1 and charges as column 2/multiset 2).
    :param list_A: Electrostatic bond strengths or column1 from brute force.
    :param list_B: Allowed charges or column2 from brute force.
    :param input_is_already_combination: Boolean to indicate if the input is already a combination of two multisets.
    :return: All unique pairings of A and B.
    """
    if input_is_already_combination:
        A_array = np.array(list_A)
        A_uns_temp, A_cts = np.unique(A_array, return_counts=True, axis=1)
        A_uns = tuple(map(tuple, A_uns_temp.T))     # transpose because currently our array is the wrong way round
    else:
        A_uns, A_cts = np.unique(list_A, return_counts=True)

    B_uns, B_cts = np.unique(list_B, return_counts=True)

    A_counts = dict(zip(A_uns, A_cts))
    B_counts = dict(zip(B_uns, B_cts))

    A_keys = list(A_counts.keys())
    B_keys = list(B_counts.keys())

    m, n = len(A_keys), len(B_keys)
    results = []

    def backtrack_new(i, j, matrix, row_sums, col_sums):
        """
        i iterates from top to bottom
        j iterates from left to right
        """
        if i == m:  # if done with all columns and because j is incremented before i also with all rows --> if done with the whole matrix
            if col_sums == [0] * n:
                # store a deep copy of the matrix
                results.append([row[:] for row in matrix])  # could also use copy.deepcopy()
            return  # independent of whether row sum is satisfied, we can terminate this branch, since were done with the row

        if j == n:  # if done with one row (because we iterated completely from left to right)
            if row_sums[i] == 0:
                backtrack_new(i + 1, 0, matrix, row_sums, col_sums)     # move to next row if row sum is satisfied
            return  # independent of whether row sum is satisfied, we can terminate this branch, since were done with the row

        max_val = min(row_sums[i], col_sums[j])
        min_val = max(0, row_sums[i] - sum(col_sums[j+1:]), col_sums[j] - sum(row_sums[i+1:]))

        for x in range(min_val, max_val + 1):
            # place x and subtract from row and column sums
            matrix[i][j] = x
            row_sums[i] -= x
            col_sums[j] -= x

            # branch from here and move to next element to the right
            backtrack_new(i, j + 1, matrix, row_sums, col_sums)

            # undo the placing of x so that the next possible value for x can be tested for the same element
            row_sums[i] += x
            col_sums[j] += x
            matrix[i][j] = 0

    # initialize matrix and row and column sums
    matrix = [[0] * n for _ in range(m)]
    row_sums = [A_counts[k] for k in A_keys]
    col_sums = [B_counts[k] for k in B_keys]

    # start the branching
    backtrack_new(0, 0, matrix, row_sums, col_sums)

    # convert the results back to lists and return both of them
    list_of_A = []
    list_of_B = []
    for matrix in results:
        list_A_unique_temp = []
        list_B_unique_temp = []
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                for k in range(matrix[i][j]):
                    list_A_unique_temp.append(A_keys[i])
                    list_B_unique_temp.append(B_keys[j])
        list_of_A.append(list_A_unique_temp)
        list_of_B.append(list_B_unique_temp)

    return list_of_A, list_of_B


def simplify_list_by_factor(list_to_simplify, simplifying_factor, Struct):
    """
    Shorten the list by finding the uniques and divide the counts by the desired factor. The order of the list is kept.
    :param list_to_simplify: The list to be shortened.
    :param simplifying_factor: The factor the counts are divided by.
    :return: The shortened list.
    """
    un, idx, cts = np.unique(list_to_simplify, return_index=True, return_counts=True)
    cts_float = (np.divide(cts, simplifying_factor))
    cts = cts_float.astype(int)
    if not np.all(cts_float == cts):
        raise Struct.error_or_warning(True, "Error: The simplifying factor is not an integer!")
    un = un[np.argsort(idx)]
    cts = cts[np.argsort(idx)]
    new_list = []
    for i in range(cts.size):
        for j in range(cts[i]):
            new_list.append(un[i])
    return new_list


def calc_imbalance(Struct, matrix_type, use_permutation_analysis=True):
    """
    Calculate the electrostatic imbalance.
    :param Struct: Structure object.
    :return: Electrostatic imbalance.
    """
    if matrix_type == "tot":
        a = Struct.a_tot_ECN
    elif matrix_type == "num":
        a = Struct.a_num_ECN

    # gather atomic information
    cations = get_cations(Struct)
    cation_charges = get_ECN_property(cations, "charge")
    calc_ECN_multiplicity(Struct)
    cation_CNs = get_ECN_property(cations, "CN")
    anions = get_anions(Struct)
    anion_charges = [abs(atom.charge) for atom in anions]
    ## anion lists need to be simplified for a_num
    if matrix_type == "num":
        anion_charges = simplify_list_by_factor(anion_charges, Struct.ECN_formula_units_in_cell, Struct)

    # step 1: calculate the deltas --> cation charge divided by CN
    ## generate a list of cation charges and CNs
    delta_2 = []
    for i in range(len(cation_CNs)):
        delta_2.append(cation_charges[i] / cation_CNs[i])

    # step 2: calculate the sum of electrostatic bond strength
    el_bond_strength = []
    for i in range(a.shape[0]):  # iterate over the rows
        el_bond_strength_temp = 0
        for j in range(a.shape[1]):  # iterate over the cols
            el_bond_strength_temp = el_bond_strength_temp + a[i, j] * delta_2[j]
        el_bond_strength.append(el_bond_strength_temp)

    # step 3: calculate the delta^2
    ## for multiple anions: assign the anion charges depending on the CN in a way that minimizes the total Y value
    ## for a_tot this is not needed since we know the exact order of the rows
    if matrix_type == "tot":    # if a_tot the order of rows is the same as the order of the anion charges
        imbalance = sum_up_to_imbalance(el_bond_strength, anion_charges)
    elif matrix_type == "num":  # for a_num the anion order with the minimal imbalance is searched (if multiple charges exist for the anions)
        if (len(set(anion_charges)) > 1) and use_permutation_analysis:     # check whether multiple charges exist for the anions
            el_bond_strength, anion_charges, shortening_ratio = simplify_imbalance_calculation(el_bond_strength, anion_charges)
            list_of_el_bond_strengths, list_of_anion_charges = perform_permutation_analysis(el_bond_strength, anion_charges)
            imbalance_list = []
            for i in range(len(list_of_el_bond_strengths)):
                imbalance_list.append(sum_up_to_imbalance(list_of_el_bond_strengths[i], list_of_anion_charges[i]))
            imbalance = min(imbalance_list)
            imbalance = imbalance * shortening_ratio
        else:
            imbalance = sum_up_to_imbalance(el_bond_strength, anion_charges)

    # step 4: divide by the number of formula units
    fu_quotient = Struct.regular_formula_units_in_cell / Struct.ECN_formula_units_in_cell

    if matrix_type == "tot":
        imbalance = imbalance / (Struct.ECN_formula_units_in_cell * fu_quotient)
    elif matrix_type == "num":
        imbalance = imbalance / fu_quotient

    # step 5: take the square root
    imbalance = math.sqrt(imbalance)

    return imbalance


def compare_matrices(Struct, matrix_type):
    """
    Compare a_tot and a_num. The result is written to "ECN_agreement" or "element_specific_agreement". The uniques and
    counts of both matrices are also stored as instance variables to later be written to the output.
    :param matrix_type: "ECN" or "element_specific".
    :param Struct: Structure object.
    :return: None.
    """
    a_tot = getattr(Struct, "a_tot_" + matrix_type)
    a_num = getattr(Struct, "a_num_" + matrix_type)
    un_tot, cts_tot = np.unique(a_tot, return_counts=True, axis=0)
    un_num, cts_num = np.unique(a_num, return_counts=True, axis=0)
    
    setattr(Struct, "uniques_a_tot_" + matrix_type, un_tot)
    setattr(Struct, "counts_a_tot_" + matrix_type, cts_tot)
    setattr(Struct, "uniques_a_num_" + matrix_type, un_num)
    setattr(Struct, "counts_a_num_" + matrix_type, cts_num)

    # try to simplify the cts of a_tot to the same as a_num (check if multiples)
    quotient = cts_tot.sum() / cts_num.sum()
    cts_tot = np.divide(cts_tot, quotient).astype(int)

    # compare uniques and counts
    if np.array_equal(un_tot, un_num) and np.array_equal(cts_tot, cts_num):
        setattr(Struct, matrix_type + "_agreement", True)
    else:
        setattr(Struct, matrix_type + "_agreement", False)


def simplify_to_elementspecific(Struct, a):
    """
    Convert an ECN-specific matrix to an element specific one.
    :param Struct: Structure object.
    :param a: ECN-specific matrix.
    :return: Element specific matrix.
    """
    # gather needed information
    cations = get_cations(Struct)
    a_type_CN = get_type_and_CN(cations)
    un_type_CN = np.unique(a_type_CN, axis=0)

    # create a list which columns in the ECN matrix belong to which element
    belong_to_same_element = []
    un_type, ind_type, cts_type = np.unique(un_type_CN[:, 0], return_index=True, return_counts=True)
    for i in range(un_type.size):
        belong_to_same_element.append(list(range(ind_type[i], ind_type[i] + cts_type[i])))

    # create new element specific matrix by adding the cols belonging to the same elements together
    a_new = np.zeros((a.shape[0], len(belong_to_same_element)), dtype=np.int8)
    for i in range(len(belong_to_same_element)):
        a_new[:, i] = a[:, belong_to_same_element[i]].sum(axis=1)

    return a_new


def check_if_real_structure_is_solution(Struct, element_specific=False):
    """
    This function checks whether the real structure is also a solution but not an SNS. The result is written to the
    datatable.
    """
    if not element_specific:
        if Struct.ECN_agreement:
            return True
        else:
            anionSplit, cationSplit = calc_ion_splits(Struct)
            a = Struct.a_tot_ECN

    else:
        if Struct.element_specific_agreement:
            return True
        else:
            anionSplit, cationSplit = calc_ion_splits(Struct, element_specific=True)
            a = Struct.a_tot_element_specific

    # get sorted anion CNs
    anion_CNs = []
    for sublist in anionSplit:
        for i in range(sublist[0]):
            anion_CNs.append(sublist[1])
    anion_CNs.sort()

    # get sorted cation CNs
    cation_CNs = []
    for cation_list in cationSplit:
        cation_CNs_temp = []
        for sublist in cation_list:
            for i in range(sublist[0]):
                cation_CNs_temp.append(sublist[1])
        cation_CNs_temp.sort()
        cation_CNs.append(cation_CNs_temp)

    # extend all CNs to account for the size of the real coordination matrix
    extension_factor = int(a.shape[0] / len(anion_CNs))
    anion_CNs_ext = []
    cation_CNs_ext = [[] for _ in cationSplit]
    for _ in range(extension_factor):
        anion_CNs_ext.extend(anion_CNs)
    anion_CNs_ext.sort()
    for i in range(len(cationSplit)):
        for _ in range(extension_factor):
            cation_CNs_ext[i].extend(cation_CNs[i])
        cation_CNs_ext[i].sort()

    # compare the row sums with the anion CNs
    if sorted(list(a.sum(axis=1))) != anion_CNs_ext:
        return False

    # compare the cation columns with the cation CNs
    for i in range(len(cation_CNs_ext)):
        if sorted(list(a[:, i])) != cation_CNs_ext[i]:
            return False

    # if none of the conditions were triggered the matrix is a solution
    return True


def write_output(Struct):
    """
    Create a dict with all instance attributes and their values. This dict is later used to create the dataframe.
    Attributes not to be outputted can be defined in "not_to_results".
    :param Struct: Structure object.
    :return: None.
    """
    not_to_results = ["atoms", "lattice_matrix", "composition", "results_dict",
                      "update_anion_coordinations_to_match_cations",
                      "filepath", "number_of_tasks_for_brute_force", "filepath", "anion_split",
                      "cation_split", "pymatgen_struct_obj"]
    members = [attr for attr in vars(Struct) if attr not in not_to_results]
    for member in members:
        member_value = getattr(Struct, member)
        Struct.results_dict[member] = member_value


def get_ranking_of_a_tot(Struct):
    """
    Get the absolute and normalized ranking of the imbalance or segregation index of a_tot in the histogram of all possible values as
    calculated using the brute force method.
    """
    ranking = None
    all_S_or_Y_values_rounded = [sublist[0] for sublist in Struct.histogram_of_minimized_parameters]

    # check whether the column values from a_tot are allowed to make sure that the matrix was sampled
    col_values_allowed = True
    for i in range(Struct.a_tot_ECN.shape[1]):
        unique_col_values = set(Struct.a_tot_ECN[:, i])
        for value in unique_col_values:
            if value not in Struct.possible_values_for_all_cols[i]:
                col_values_allowed = False
                break

    # gather the correct value (Sigma or Y)
    if Struct.parameter_to_be_minimized_in_brute_force == "imbalance_with_ranking":
        S_or_Y_tot_rounded = round(Struct.Y_tot, 4)
    elif Struct.parameter_to_be_minimized_in_brute_force == "segregation_with_ranking":
        S_or_Y_tot_rounded = round(Struct.S_tot, 4)

    # find the index if the matrix was sampled
    if col_values_allowed:
        # I use try here because if input_simplification was used, the matrix might still not be sampled
        try:
            ranking = all_S_or_Y_values_rounded.index(S_or_Y_tot_rounded)
            if len(all_S_or_Y_values_rounded) > 1:
                normalized_ranking = ranking / (len(all_S_or_Y_values_rounded) - 1)
            else:
                normalized_ranking = 0
            return ranking, normalized_ranking
        except ValueError:  # happens when the matrix was not sampled because the allowed values per column were not sufficient
            pass

    # if the matrix was not sampled, check whether the value is within the histogram of the other values
    value_contained = False
    for i, value in enumerate(all_S_or_Y_values_rounded):
        if value >= S_or_Y_tot_rounded:
            ranking = all_S_or_Y_values_rounded.index(value) + 0.5
            value_contained = True
            break
    if not value_contained:
        ranking = "above " + str(len(all_S_or_Y_values_rounded) - 1)
    return ranking, None
