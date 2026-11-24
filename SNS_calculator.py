import numpy as np
import itertools


def calc_ion_splits(Struct, element_specific=False):
    """
    Calculate the splitting of anions and cations via the Beck rules. The cation splitting is calculated ECN-specific.
    :param element_specific: Calculate splits element specific instead of ECN-specific.
    :param Struct: Structure object.
    :return: Splitting of anions, splitting of cations.
    """
    # generate numpy array from that list
    a_indices_coord_cat_ECN = np.asarray(Struct.SNS_calc_input_cations_ECN)
    a_indices_coord_an = np.asarray(Struct.SNS_calc_input_anions)

    # calculate r (at the moment only working for a single type of anion)
    r_uppart = a_indices_coord_cat_ECN[:, 1].sum(axis=0)
    r = r_uppart / a_indices_coord_an[0, 1]

    # find adjacent integers
    rIntLower = int(r)
    rIntHigher = rIntLower + 1

    # calculate the number of cations the anions are coordinated by
    anionSplit1 = r_uppart - a_indices_coord_an[0, 1] * rIntLower
    anionSplit2 = a_indices_coord_an[0, 1] - anionSplit1

    # calculate how those split anions are coordinated
    if r_uppart == (anionSplit1 * rIntLower + anionSplit2 * rIntHigher):
        anionSplit = [[anionSplit1, rIntLower], [anionSplit2, rIntHigher]]  # write to list to later be accessed

    if r_uppart == (anionSplit1 * rIntHigher + anionSplit2 * rIntLower):
        anionSplit = [[anionSplit1, rIntHigher], [anionSplit2, rIntLower]]  # write to list to later be accessed

    # calculate how often the different cationic species coordinate the anions
    rCatList = []
    rCatUpperList = []
    r_temp = 0

    if element_specific:
        for i in range(a_indices_coord_cat_ECN.shape[0]):  # check whether the following atoms belong to the same species and calculate r if not
            r_temp = r_temp + a_indices_coord_cat_ECN[i, 1]

            if (i + 1) >= a_indices_coord_cat_ECN.shape[0]:
                rCatUpperList.append(r_temp)
                rCatList.append(r_temp / a_indices_coord_an[0, 1])
                break

            if a_indices_coord_cat_ECN[i, 0] != a_indices_coord_cat_ECN[i + 1, 0]:
                rCatUpperList.append(r_temp)
                rCatList.append(r_temp / a_indices_coord_an[0, 1])
                r_temp = 0
    else:
        for i in range(a_indices_coord_cat_ECN.shape[0]):
            r_temp = r_temp + a_indices_coord_cat_ECN[i, 1]
            rCatUpperList.append(r_temp)
            rCatList.append(r_temp / a_indices_coord_an[0, 1])
            r_temp = 0

    # calculate the adjacent integers and add them to a list
    rCatListInt = []

    for i in range(len(rCatList)):
        rCatListInt.append([int(rCatList[i]), int(rCatList[i]) + 1])

    # calculate how often the anions coordinate the different cation species
    cationSplitOptions = []

    # we only need the lower integers here
    for i in range(len(rCatListInt)):
        cationSplitOptions_temp = rCatUpperList[i] - a_indices_coord_an[0, 1] * rCatListInt[i][0]
        cationSplitOptions.append([cationSplitOptions_temp, a_indices_coord_an[0, 1] - cationSplitOptions_temp])

    # calculate which split option is correct
    cationSplit = []

    for i in range(len(cationSplitOptions)):
        if (rCatUpperList[i]) == (cationSplitOptions[i][0] * rCatListInt[i][0] + cationSplitOptions[i][1] * rCatListInt[i][1]):
            cationSplit.append([[cationSplitOptions[i][0], rCatListInt[i][0]], [cationSplitOptions[i][1], rCatListInt[i][1]]])

        else:
            cationSplit.append([[cationSplitOptions[i][1], rCatListInt[i][0]], [cationSplitOptions[i][0], rCatListInt[i][1]]])

    return anionSplit, cationSplit


def check_which_rows_are_wrong(a, anion_CN):
    """
    Check which rows of the array have a wrong sum and whether the sum is too high or too low.
    :param a: Coordination matrix.
    :param anion_CN: List of calculated anion CN.
    :return: Array of deviations of the row sum from the calculated anion CN.
    """
    row_sums = a.sum(axis=1)
    argsort_ind = np.argsort(row_sums)      # use argsort since I need to know the original order
    row_sums = row_sums[argsort_ind]
    anion_CN.sort()

    row_deviations = np.array([row_sum - anion_CN[ind] for ind, row_sum in enumerate(row_sums)])
    row_deviations = row_deviations[np.argsort(argsort_ind)]    # to get back the original row order
    return row_deviations


def marble_solver(SNS_calc_input_cations_ECN, SNS_calc_input_anions):
    """
    Calculate a single SNS according to Beck's "marble method".
    """
    # create a list with all marbles (the index is the number of the ECN lage and each index occurs is often as its chemindex)
    marbles = []
    for index, sublist in enumerate(SNS_calc_input_cations_ECN):
        for chemindex in range(sublist[1]):
            marbles.append(index)

    # divide the list into sublists based on the number of slots (number of anions)
    number_of_slots = SNS_calc_input_anions[0][1]
    marbles_in_slots = [marbles[x:x+number_of_slots] for x in range(0, len(marbles), number_of_slots)]

    # convert marbles_in_slots into coordination matrix --> create a matrix for each sublist and sum the matrices together
    a = np.zeros([number_of_slots, index + 1], dtype=np.int8)
    for sublist in marbles_in_slots:
        for i, value in enumerate(sublist):
            a[i, value] += 1

    return a


def get_all_marble_solutions(Struct):
    """
    Calculate multiple SNS according to Beck's "marble method".
    """
    # generate all possible orderings of the sublists in the cationic input
    list_indices = list(range(0, len(Struct.SNS_calc_input_cations_ECN)))
    permutations = list(itertools.permutations(list_indices))

    # generate inputs from permutations and calculate marble solutions
    marble_solutions = []
    for permutation in permutations:
        new_SNS_calc_input_cations_ECN = [Struct.SNS_calc_input_cations_ECN[x] for x in permutation]
        solution = marble_solver(new_SNS_calc_input_cations_ECN, Struct.SNS_calc_input_anions)
        # reorder columns to get back to original input
        permutation_with_index = [(item, idx) for idx, item in enumerate(permutation)]
        permutation_with_index.sort(key=lambda x: x[0])   # sort() itself should also be enough but just to make sure
        col_order = [sublist[1] for sublist in permutation_with_index]
        marble_solutions.append(solution[:, col_order])

    if len(marble_solutions) > 1:
        # compare uniques and counts of all SNS and find all unique coordination matrices
        ## create a list with combined uniques and counts of all matrices in all_SNS
        combined_un_cts_list = []
        for SNS in marble_solutions:
            un, cts = np.unique(SNS, return_counts=True, axis=0)    # here its axis=0 because the arrays are already transposed
            combined_un_cts = np.concatenate([un.ravel(), cts])
            combined_un_cts_list.append(list(combined_un_cts))

        ## get the indices of the unique matrices in the list (gets all indices of uniques)
        indices_of_uniques = {}
        for index, combined_un_cts in enumerate(combined_un_cts_list):
            indices_of_uniques.setdefault(tuple(combined_un_cts), []).append(index)

        ## retrieve the unique SNS by index (if multiple occasions/indices, only the first occasion of the matrix is saved)
        unique_SNS = [marble_solutions[indices[0]] for indices in list(indices_of_uniques.values())]

    else:
        unique_SNS = marble_solutions

    if len(unique_SNS) > 1:
        Struct.error_or_warning(False, "Warning: Multiple SNS exist! The first one was chosen for further calculations. A full list of all SNS can be found in the datatable.")
        Struct.multiple_SNS_list = unique_SNS
        Struct.a_num_ECN = unique_SNS[0]
    else:
        Struct.a_num_ECN = unique_SNS[0]
