from SNS_calculator import calc_ion_splits
import numpy as np
import itertools
from more_itertools import distinct_permutations as idp
import multiprocessing as mp
import copy
import math
from output_generation import sum_up_to_imbalance, get_ECN_property, simplify_list_by_factor, simplify_imbalance_calculation, perform_permutation_analysis
from matrix_generation import get_cations, get_anions
# progressbar
from tqdm import tqdm


def filter_by_anion_CN(a, anion_CNs):
    """
    Return True if array has correct row sums and False if not.
    """
    #a_temp = np.vstack(array)  # I'll keep the array (rows and columns swapped) in this way because transposing would add computing time
    if sorted(list(a.sum(axis=1))) == anion_CNs:    # here it is axis=1 because the matrices are already transposed
        return True
    return False


def filter_by_col_values(a, cationSplit):
    """
    Return True if all columns only contain adjacent integers (principle of simplicity).
    """
    allowed_values = []
    for sublist in cationSplit:
        allowed_values_in_col = [subsublist[1] for subsublist in sublist if subsublist[0] > 0]
        allowed_values.append(set(allowed_values_in_col))
    for i in range(a.shape[1]):
        col_values = set(a[:, i])
        if col_values != allowed_values[i]:
            return False

    return True


def calc_simple_segregation(array, sqrt=False, fu=1):
    """
    Simplified version of calc_segregation. Does not calculate a real segregation index but just a simplified version of
    it to find the SNS. The segregation index is rounded to 4 decimal places to prevent float precision errors when
    comparing the values to find the minimum segregation index.
    :return: Pseudo Segregation index.
    """
    a = np.array(array)
    # step 1: calculate the deltas
    delta = a.sum(axis=1) / a.shape[1]

    # step 2: calculate the delta^2 + delta^2
    #segregation = 0
    #for i in range(a.shape[0]):  # iterate over the rows
    #    for j in range(a.shape[1]):  # iterate over the cols
    #        segregation = segregation + (a[i, j] - delta[j]) ** 2
    segregation = np.sum((a - delta[:, np.newaxis]) ** 2)   # same as above optimized to run with numpy (approximately 10 times faster than nested for loop)

    # apply fu if necessary
    if fu != 1:
        segregation = segregation / fu

    if sqrt:
        segregation = math.sqrt(segregation)

    return round(segregation, 4)


def calc_imbalance_simple(a, cation_CNs, cation_charges, anion_charges, sqrt=False, fu=1):
    """
    :param a: Matrix that is not transposed yet (rows and cols are in the wrong order).
    Calculate a simplified version of the electrostatic imbalance (no formula units and no square root).
    """
    a = np.array(a)     # careful the matrix is not transposed so rows and columns are swapped
    # step 1: calculate the deltas --> cation charge divided by CN
    ## generate a list of cation charges and CNs
    delta_2 = []
    for i in range(len(cation_CNs)):
        delta_2.append(cation_charges[i] / cation_CNs[i])

    # step 2: calculate the sum of electrostatic bond strength
    el_bond_strength = []
    for i in range(a.shape[1]):  # iterate over the rows
        el_bond_strength_temp = 0
        for j in range(a.shape[0]):  # iterate over the cols
            el_bond_strength_temp = el_bond_strength_temp + a[j, i] * delta_2[j]
        el_bond_strength.append(el_bond_strength_temp)

    # step 2.5: If multiple anion charges are present perform permutation analysis
    if len(set(anion_charges)) > 1:
        el_bond_strength, anion_charges, shortening_ratio = simplify_imbalance_calculation(el_bond_strength, anion_charges)
        list_of_el_bond_strengths, list_of_anion_charges = perform_permutation_analysis(el_bond_strength, anion_charges)
        imbalance_list = []
        for i in range(len(list_of_el_bond_strengths)):
            imbalance_list.append(sum_up_to_imbalance(list_of_el_bond_strengths[i], list_of_anion_charges[i]))
        imbalance = min(imbalance_list)
        imbalance = imbalance * shortening_ratio
    else:
        # step 3: calculate the delta^2
        imbalance = sum_up_to_imbalance(el_bond_strength, anion_charges)

    # step 4: apply fu if necessary
    if fu != 1:
        imbalance = imbalance / fu

    # step 5: take the square root
    if sqrt:
        imbalance = math.sqrt(imbalance)

    return imbalance


def flatten_nested_lists_in_tuple_of_lists(tuple_that_contains_nested_list):
    """
    Flattens this: ([(0, 0, 0, 0, 0, 0, 1, 2, 2, 2), (0, 1, 1, 1, 1, 1, 0, 0, 0, 0)], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    to this: ((0, 0, 0, 0, 0, 0, 1, 2, 2, 2), (0, 1, 1, 1, 1, 1, 0, 0, 0, 0), [1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    """
    flattened_list = []
    for sublist in tuple_that_contains_nested_list:
        for subsublist in sublist:
            if isinstance(subsublist, tuple):
                flattened_list.append(subsublist)
            else:
                flattened_list.append(sublist)
                break
    return flattened_list


def perform_brute_force_calculation(Struct):
    """
    Calculate the SNS using a brute force algorithm. The column permutations are calculated using the Beck rules.
    :param Struct: Structure object.
    :return: None.
    """
    Struct.error_or_warning(False, "Runtime information: SNS calculation is executed using brute force algorithm.")
    anionSplit, cationSplit = calc_ion_splits(Struct)

    if len(cationSplit) == 1:   # only 1 column matrix --> only one unique matrix, can be returned immediately
        print("Matrix only consists of 1 column, only 1 unique matrix exists.", flush=True)
        SNS = []
        for sublist in cationSplit[0]:
            for i in range(sublist[0]):
                SNS.append(sublist[1])
        Struct.a_num_ECN = np.transpose(np.array([SNS]))   # the np.array([]) is necessary to raise the ndim of the array from 1 to 2
        return None

    # generate all possible permutations for each col and get min and max values that can be reached as col sums
    col_permutations_values = []
    col_multisets = []
    min_value_to_add = 0
    max_value_to_add = 0
    possible_values_for_all_cols = []
    if Struct.parameter_to_be_minimized_in_brute_force == "imbalance" or Struct.parameter_to_be_minimized_in_brute_force == "imbalance_with_ranking" or Struct.parameter_to_be_minimized_in_brute_force == "segregation_with_ranking":
        number_of_rows = np.array(cationSplit[0])[:, 0].sum()
        row_sums = [x[1] for x in Struct.SNS_calc_input_cations_ECN]

        column_r_values = [row_sum / number_of_rows for row_sum in row_sums]
        # apply integer + and - according to subtract_from_allowed_integers_for_imbalance and add_to_...
        for i, cation_list in enumerate(cationSplit):
            possible_values = [x[1] for x in cation_list]
            if 0 in [x[0] for x in cation_list]:    # that means that all values are the same --> only the upper boundary is included in possible_values and I have to add the lower one manually
                possible_values.append(min(possible_values))

            # also add the allowed values according to interval_in_which_adjacent_integer_is_allowed
            r_value_added = column_r_values[i] + Struct.interval_in_which_adjacent_integer_is_allowed
            r_value_subtracted = column_r_values[i] - Struct.interval_in_which_adjacent_integer_is_allowed
            interval_values = []
            interval_values.append(math.ceil(r_value_added))
            interval_values.append(math.floor(r_value_added))
            interval_values.append(math.ceil(r_value_subtracted))
            interval_values.append(math.floor(r_value_subtracted))
            interval_ranges = list(range(min(interval_values), max(interval_values) + 1))
            interval_ranges = [value for value in interval_ranges if value >= 0]

            possible_values = list(set(possible_values + interval_ranges))
            print("Allowed value(s) for column " + str(i + 1) + " (r=" + str(column_r_values[i]) + "): " + str(possible_values))
            possible_values_for_all_cols.append(possible_values)

            vals = [x for x in itertools.combinations_with_replacement(possible_values, number_of_rows) if sum(x) == row_sums[i]]
            col_multisets.append(vals)
    else:
        for cation_list in cationSplit:
            cation_CNs_temp = []
            for sublist in cation_list:
                for i in range(sublist[0]):
                    cation_CNs_temp.append(sublist[1])
            min_value_to_add += min(cation_CNs_temp)
            max_value_to_add += max(cation_CNs_temp)
            col_permutations_values.append(list(idp(cation_CNs_temp)))
            possible_values_for_all_cols.append(set(cation_CNs_temp))

    Struct.possible_values_for_all_cols = possible_values_for_all_cols

    # get sorted anion CNs
    anion_CNs = []
    for sublist in anionSplit:
        for i in range(sublist[0]):
            anion_CNs.append(sublist[1])
    anion_CNs.sort()

    # get cation properties for when Y minimization should be performed
    cations = get_cations(Struct)
    cation_charges = get_ECN_property(cations, "charge")
    cation_CNs = get_ECN_property(cations, "CN")
    anions = get_anions(Struct)
    anion_charges = [abs(atom.charge) for atom in anions]
    anion_charges = simplify_list_by_factor(anion_charges, Struct.ECN_formula_units_in_cell, Struct)

    print("Number of multisets for columns:", [len(x) for x in col_multisets], flush=True)
    print("Generating matrices.", len(col_multisets) - 1, "cycle(s) necessary.", flush=True)  # otherwise the progressbar might be shown before the print statement

    # we can initialize old_multisets with the first column
    old_multisets = col_multisets[0]

    for i in range(len(col_multisets) - 1):                 # iterate over the columns, +1 because e.g. for 3 columns we need to combine 2 times
        new_multisets = []
        for j in range(len(old_multisets)):                 # iterate over all multisets of the current column
            for k in range(len(col_multisets[i + 1])):      # iterate over all multisets of the next column
                if i == 0:
                    left_multisets, right_multisets = perform_permutation_analysis(old_multisets[j], col_multisets[i + 1][k])
                    new_multisets.extend(list(zip(left_multisets, right_multisets)))
                else:
                    left_multisets_transposed_tuples, right_multisets = perform_permutation_analysis(old_multisets[j], col_multisets[i + 1][k], input_is_already_combination=True)
                    left_multisets = [list(zip(*transposed_tuples)) for transposed_tuples in left_multisets_transposed_tuples]      # because the cols and rows in our tuple are the wrong way round --> this is basically transposing a tuple like a numpy array
                    new_multisets.extend(list(zip(left_multisets, right_multisets)))

        # when the first list passed to perform_permutation_analysis() was already a combination, we need to flatten the results
        if i > 0:
            new_multisets = [flatten_nested_lists_in_tuple_of_lists(multiset) for multiset in new_multisets]

        # update old_multisets
        old_multisets = copy.deepcopy(new_multisets)

        print("Cycle", i + 1, "finished with", len(new_multisets), "unique matrices!", flush=True)

    array_permutations = new_multisets


    # calculate the segregation indices or electrostatic imbalances
    if Struct.parameter_to_be_minimized_in_brute_force == "imbalance":
        print("Scanning arrays for the minimal electrostatic imbalance.")
        with mp.Pool(Struct.number_of_tasks_for_brute_force) as pool:     # not sure if multiprocessing is really necessary here
            all_S_or_Y_values = pool.starmap(calc_imbalance_simple, tqdm(zip(array_permutations, itertools.repeat(cation_CNs), itertools.repeat(cation_charges), itertools.repeat(anion_charges), itertools.repeat(True)), total=len(array_permutations), bar_format='{l_bar}{bar:35}{r_bar}{bar:-35}'))
    elif Struct.parameter_to_be_minimized_in_brute_force == "imbalance_with_ranking":
        print("Scanning arrays for the minimal electrostatic imbalance.")
        formula_units = Struct.regular_formula_units_in_cell / Struct.ECN_formula_units_in_cell
        with mp.Pool(Struct.number_of_tasks_for_brute_force) as pool:     # not sure if multiprocessing is really necessary here
            all_S_or_Y_values = pool.starmap(calc_imbalance_simple, tqdm(zip(array_permutations, itertools.repeat(cation_CNs), itertools.repeat(cation_charges), itertools.repeat(anion_charges), itertools.repeat(True), itertools.repeat(formula_units)), total=len(array_permutations), bar_format='{l_bar}{bar:35}{r_bar}{bar:-35}'))
    elif Struct.parameter_to_be_minimized_in_brute_force == "segregation_with_ranking":
        print("Scanning arrays for the minimal segregation index.")
        formula_units = Struct.regular_formula_units_in_cell / Struct.ECN_formula_units_in_cell
        with mp.Pool(Struct.number_of_tasks_for_brute_force) as pool:     # not sure if multiprocessing is really necessary here
            all_S_or_Y_values = pool.starmap(calc_simple_segregation, tqdm(zip(array_permutations, itertools.repeat(True), itertools.repeat(formula_units)), total=len(array_permutations), bar_format='{l_bar}{bar:35}{r_bar}{bar:-35}'))
    else:
        print("Scanning arrays for the minimal segregation index.")
        with mp.Pool(Struct.number_of_tasks_for_brute_force) as pool:     # not sure if multiprocessing is really necessary here
            all_S_or_Y_values = pool.map(calc_simple_segregation, tqdm(array_permutations, total=len(array_permutations), bar_format='{l_bar}{bar:35}{r_bar}{bar:-35}'))

    # collect all matrices with minimal segregation indices and sort columns in original order
    min_S_or_Y_value = min(all_S_or_Y_values)
    min_val_indices = [x for x in range(len(all_S_or_Y_values)) if math.isclose(all_S_or_Y_values[x], min_S_or_Y_value, rel_tol=1e-9, abs_tol=1e-12)]

    if Struct.parameter_to_be_minimized_in_brute_force == "imbalance_with_ranking":
        all_S_or_Y_values_rounded = [round(value, 4) for value in all_S_or_Y_values]
        values_uns, values_cts = np.unique(all_S_or_Y_values_rounded, return_counts=True)
        Struct.histogram_of_minimized_parameters = list(zip(values_uns, values_cts))
    if Struct.parameter_to_be_minimized_in_brute_force == "segregation_with_ranking":
        all_S_or_Y_values_rounded = [round(value, 4) for value in all_S_or_Y_values]
        values_uns, values_cts = np.unique(all_S_or_Y_values_rounded, return_counts=True)
        Struct.histogram_of_minimized_parameters = list(zip(values_uns, values_cts))

    if len(col_multisets) > 1:   # if more than 1 column
        all_SNS = [np.transpose(np.vstack(array_permutations[x])) for x in min_val_indices]
    else:   # if only 1 column matrix
        all_SNS = [np.transpose(np.array([array_permutations[x]])) for x in min_val_indices]    # the np.array([]) is necessary to raise the ndim of the array from 1 to 2

    if len(all_SNS) > 1:
        # compare uniques and counts of all SNS and find all unique coordination matrices
        ## create a list with combined uniques and counts of all matrices in all_SNS
        combined_un_cts_list = []
        for SNS in all_SNS:
            un, cts = np.unique(SNS, return_counts=True, axis=0)    # here its axis=0 because the arrays are already transposed
            combined_un_cts = np.concatenate([un.ravel(), cts])
            combined_un_cts_list.append(list(combined_un_cts))

        ## get the indices of the unique matrices in the list (gets all indices of uniques)
        indices_of_uniques = {}
        for index, combined_un_cts in enumerate(combined_un_cts_list):
            indices_of_uniques.setdefault(tuple(combined_un_cts), []).append(index)

        ## retrieve the unique SNS by index (if multiple occasions/indices, only the first occasion of the matrix is saved)
        unique_SNS = [all_SNS[indices[0]] for indices in list(indices_of_uniques.values())]

    else:
        unique_SNS = all_SNS

    if Struct.parameter_to_be_minimized_in_brute_force == "imbalance" or Struct.parameter_to_be_minimized_in_brute_force == "imbalance_with_ranking":
        unique_SNS_new = unique_SNS
    elif Struct.parameter_to_be_minimized_in_brute_force == "segregation_with_ranking":
        # since we allow a wider range of column values we also need to check that the column values only contain adjacent integers for the "real" SNS
        unique_SNS_new = []
        min_segregation_but_no_SNS = []
        for SNS in unique_SNS:
            if filter_by_anion_CN(SNS, anion_CNs) and filter_by_col_values(SNS, cationSplit):
                unique_SNS_new.append(SNS)
            else:
                min_segregation_but_no_SNS.append(SNS)
        Struct.matrices_with_min_segregation_but_not_SNS = min_segregation_but_no_SNS
    else:
        # Filter out matrices with wrong row sums (anion CNs) --> according to Beck the SNS needs to fulfill the principle of simplicity (adjacent integers)!
        unique_SNS_new = []
        min_segregation_but_no_SNS = []
        for SNS in unique_SNS:
            if filter_by_anion_CN(SNS, anion_CNs):
                unique_SNS_new.append(SNS)
            else:
                min_segregation_but_no_SNS.append(SNS)
        Struct.matrices_with_min_segregation_but_not_SNS = min_segregation_but_no_SNS

    if len(unique_SNS) > 1:
        Struct.error_or_warning(False, "Warning: Multiple SNS exist! The first one was chosen for further calculations. A full list of all SNS can be found in the datatable.")
        Struct.multiple_SNS_list = unique_SNS_new
        Struct.a_num_ECN = unique_SNS_new[0]
        print("Calculation finished with", len(unique_SNS_new), "unique matrices!")
    else:
        Struct.a_num_ECN = unique_SNS_new[0]
        print("Calculation finished with 1 unique matrix!")
