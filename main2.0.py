from struct_class import Structure
from file_operations import reset_output_files, get_files, check_config_for_parameter
from exception_class import FatalError
import pandas as pd
import time

# multiprocessing
import pebble
import concurrent.futures
import itertools

# progressbar --> encapsulates the iterator
from tqdm import tqdm

# disable FutureWarnings
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


def task(file_filepath_df, brute_force=False):
    start_time = time.time()
    file = file_filepath_df[0]
    filepath = file_filepath_df[1]
    use_permutation_analysis = file_filepath_df[2]
    struct = Structure(file, filepath)
    try:
        struct.import_structure()
        struct.getCharges()
        struct.findNeighbors()
        struct.generate_tot_matrix()
        struct.generate_num_matrix(brute_force)
        struct.calc_matrix_parameters_num(use_permutation_analysis)
        struct.calc_matrix_parameters_tot()
        full_calculation_time = time.time() - start_time
        struct.generate_output(full_calculation_time)
    except FatalError:
        struct.write_error_output()
    return struct.results_dict


def execute_multiprocessing(all_files, filepath, TIMEOUT_SECONDS, use_permutation_analysis=True):
    list_of_results_dicts = []
    with pebble.ProcessPool() as pool:
        future = pool.map(task, list(zip(all_files, itertools.repeat(filepath), itertools.repeat(use_permutation_analysis))), timeout=TIMEOUT_SECONDS)
        iterator = future.result()
        for i in tqdm(range(len(all_files)), bar_format='{l_bar}{bar:100}{r_bar}{bar:-100}'):  # for loop because we also want the index for the TimeoutErrors
            try:
                list_of_results_dicts.append(next(iterator))
            except concurrent.futures.TimeoutError:
                error_dict = {"filename": all_files[i], "irregularities": "Error: Task timeout after exceeding maximum calculation time of " + str(TIMEOUT_SECONDS) + "s."}
                list_of_results_dicts.append(error_dict)
    return list_of_results_dicts


def main():
    # clear output dir
    reset_output_files()

    # check whether .cif or .inp shall be used and import files
    all_files = get_files("input/", "cif")

    # write log with all files
    with open("output/file_log.txt", "w") as f:
        for i in range(len(all_files)):
            f.write(str(i + 1) + "\t" + all_files[i] + "\n")

    # prepare datatable
    list_of_results_dicts = []

    # execute brute force if necessary
    if check_config_for_parameter("perform_brute_force_calculation"):
        for index, file in enumerate(all_files):
            print("Executing brute force algorithm for:", file, "(" + str(index + 1) + "/" + str(len(all_files)) + ").")
            list_of_results_dicts.append(task([file, "input/", True], brute_force=True))
            # since the calculations take a long time the datatable is already written between cycles
            df = pd.DataFrame(list_of_results_dicts)
            df.to_pickle("output/datatable.pkl")

    else:
        # multiprocess the CIFs
        TIMEOUT_SECONDS = check_config_for_parameter("timeout_in_seconds")  # if no value is set in config "None" is passed and no Timeout limit is applied

        try:
            # normal multiprocessing (no brute force)
            list_of_results_dicts = execute_multiprocessing(all_files, "input/", TIMEOUT_SECONDS, use_permutation_analysis=True)
        except KeyboardInterrupt:
            pass

        # for brute force the entries are added to the datatable after each CIF already (so it does not need to be done here)
        df = pd.DataFrame(list_of_results_dicts)
        df.to_pickle("output/datatable.pkl")


if __name__ == '__main__':
    main()
