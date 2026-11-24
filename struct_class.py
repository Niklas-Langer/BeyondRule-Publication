from file_operations import read_config
from import_cif import importCIF, expand_unit_cell
from neighbor_methods import calcDistances, calcNeighbors, calc_neighbors_chemenv, calc_neighbors_localenv, remove_supercell_atoms, sort_atoms, check_for_CN_0, check_for_ions_with_same_charge_within_coordination_sphere
from charge_determination import get_chem_formula, get_composition, calc_charges, recalculate_charge_signs, write_charges_to_atoms, contains_wrong_charges, elements_in_formula_and_sites_agree, check_for_different_anions, input_charges_from_file, input_charges_from_cif, all_atoms_already_have_charges
from matrix_generation import generate_a_tot_thc, generate_a_tot_full, generate_a_tot_ECN, generate_input_for_SNS_calc
from SNS_calculator import calc_ion_splits, get_all_marble_solutions
from output_generation import calc_segregation, calc_imbalance, compare_matrices, simplify_to_elementspecific, write_output, calc_regular_formula_units, check_if_real_structure_is_solution, get_ranking_of_a_tot, write_ECN_column_dict, write_CN_to_dict
from brute_force_method import perform_brute_force_calculation
from exception_class import FatalError
import time
import multiprocessing as mp

class MyAtom(object):
    def __init__(self, id, atomtype, pos, original_cell, occ, shares_pos_with, charge_sign, charge, CN):
        self.id = id
        self.atomtype = atomtype
        self.pos = pos
        self.original_cell = original_cell      # atom is contained in original cell (before expansion into supercell)
        self.neighbor_ids = []
        self.neighbor_distances = []
        self.charge_sign = charge_sign   # p (positive), n (negative) or u (unknown)
        self.charge = charge
        self.ECN_multiplicity = None
        self.CN = CN
        self.occ = occ
        self.shares_pos_with = shares_pos_with
        self.site_label = None


class Structure(object):
    def __init__(self, filename, filepath):
        self.pymatgen_struct_obj = None
        self.irregularities = ""
        self.filename = filename
        self.parameter_to_be_minimized_in_brute_force = "segregation"
        self.interval_in_which_adjacent_integer_is_allowed = 0  # e.g. for a value of 0.1 with r = 0.9 this would also allow 2 (in addition to 0 and 1)
        self.filepath = filepath
        self.atoms = []
        self.lattice_matrix = None
        self.chemical_formula = None
        self.composition = None
        self.CN_dict_extended = None
        self.ECN_col_dict = None
        self.contains_unordered_site = None
        self.contains_multiple_anion_species = None
        self.contains_multiple_anion_charges = None
        self.regular_formula_units_in_cell = None
        self.ECN_formula_units_in_cell = None
        self.neighbor_calculation_method = "LG_reciprocal"     # LG_reciprocal = reciprocal Largest Gap (default), enter float value for fixed cutoff
        self.neighbor_restriction = "ALL"    # OC = Opposite Charge, ALL = All atoms
        self.gap_limit = 3.0        # default value, changeable via config
        self.same_charge_cutoff = False     # if gap would lead to same charge coordination use cutoff to prevent this
        self.lg_min_cn = 0
        self.lg_max_cn = 999
        self.LG_confidence = None       # lowest value of LG_confidence: 0 = unsure, 1 = sure
        self.cation_neighboring_cation = None
        self.anion_neighboring_anion = None
        self.longest_cation_anion_distance = None
        self.a_tot_thc = None
        self.a_tot_full = None
        self.a_tot_ECN = None
        self.a_tot_element_specific = None
        self.anion_split = None
        self.cation_split = None
        self.SNS_calc_input_cations = None
        self.SNS_calc_input_cations_ECN = None
        self.SNS_calc_input_anions = None
        self.SNS_normalized_cationic_input = None
        self.a_num_ECN = None
        self.a_num_element_specific = None
        self.uniques_a_tot_ECN = None
        self.counts_a_tot_ECN = None
        self.uniques_a_num_ECN = None
        self.counts_a_num_ECN = None
        self.uniques_a_tot_element_specific = None
        self.counts_a_tot_element_specific = None
        self.uniques_a_num_element_specific = None
        self.counts_a_num_element_specific = None
        self.S_tot = None
        self.S_num = None
        self.Y_tot = None
        self.Y_num = None
        self.ECN_agreement = None
        self.element_specific_agreement = None
        self.SNS_calculation_time = None
        self.full_calculation_time = None
        self.timeout_in_seconds = None
        self.real_structure_ECN_is_solution = None
        self.real_structure_element_specific_is_solution = None
        self.possible_values_for_all_cols = None
        self.histogram_of_minimized_parameters = None
        self.ranking_of_a_tot_in_histogram = None
        self.normalized_ranking_of_a_tot_in_histogram = None
        self.results_dict = dict()
        self.update_anion_coordinations_to_match_cations = False
        self.charge_determination_method = "charge_neutrality_common_os"
        self.perform_brute_force_calculation = False
        self.multiple_SNS_list = None
        self.matrices_with_min_segregation_but_not_SNS = None
        self.number_of_tasks_for_brute_force = mp.cpu_count()

    def error_or_warning(self, fatal, message):
        self.irregularities += message
        if fatal:
            raise FatalError

    def create_atom(self, id, atomtype, pos, original_cell, occ, shares_pos_with, charge_sign="u", charge=None, CN=None):
        myatom = MyAtom(id, atomtype, pos, original_cell, occ, shares_pos_with, charge_sign, charge, CN)
        self.atoms.append(myatom)

    def import_structure(self):
        self.chemical_formula = get_chem_formula(self.filename)
        self.composition = get_composition(self)
        read_config(self)
        importCIF(self, self.filename, self.filepath)

    def read_input_file(self):
        read_config(self)

    def getCharges(self):
        if self.charge_determination_method == "cif_file":
            try:
                input_charges_from_cif(self)
            except KeyError:
                self.error_or_warning(True, "Error: CIF file contains no charges.")

        elif self.charge_determination_method == "charges_file":
            try:
                input_charges_from_file(self)
            except FileNotFoundError:
                self.error_or_warning(True, "Error: No charge file available.")

        else:   # self.charge_determination_method == "charge_neutrality_common_os"
            calc_charges(self, 0.1)

        elements_in_formula_and_sites_agree(self)
        if not all_atoms_already_have_charges(self):  # if input from .cif or .charges file was used the charges are already assigned at this point
            if contains_wrong_charges(self.composition):
                try:
                    recalculate_charge_signs(self.composition)
                except ValueError:  # happens when no oxidation states are available for the element (e.g. He)
                    self.error_or_warning(True, "Error: Unable to assign charge signs.")
            if contains_wrong_charges(self.composition):
                self.error_or_warning(True, "Error: Unable to assign charge signs.")
            write_charges_to_atoms(self)
        check_for_different_anions(self)


    def execute_find_neighbors_algorithm(self):
        expand_unit_cell(self)
        if self.neighbor_calculation_method == "chemenv":
            try:
                calc_neighbors_chemenv(self)
            except TypeError:
                self.error_or_warning(True, "Error: ChemEnv yielded NoneType.")
        elif str(self.neighbor_calculation_method).split(":", 1)[0] == "localenv":   # localenv has method as argument following ":"
            try:
                calc_neighbors_localenv(self, self.neighbor_calculation_method.split(":", 1)[1])
            except AttributeError:
                self.error_or_warning(True, "Error: LocalEnv was unable to determine the CN probably due to unordered site.")
            except TypeError:
                self.error_or_warning(True, "Error: LocalEnv failed for unknown reason.")
        else:
            try:
                calcDistances(self.atoms, 10, self.neighbor_restriction)
            except ValueError:
                self.error_or_warning(True, "Error: No neighbors found, probably due to only one atomic position in CIF.")
            calcNeighbors(self, self.neighbor_calculation_method)

    def findNeighbors(self):
        self.execute_find_neighbors_algorithm()
        check_for_ions_with_same_charge_within_coordination_sphere(self)
        remove_supercell_atoms(self.atoms)
        check_for_CN_0(self)

    def generate_tot_matrix(self):
        self.atoms = sort_atoms(self.atoms)
        generate_a_tot_thc(self)
        generate_a_tot_full(self)
        generate_a_tot_ECN(self)

    def generate_num_matrix(self, brute_force=False):
        calc_regular_formula_units(self)
        generate_input_for_SNS_calc(self)
        self.anion_split, self.cation_split = calc_ion_splits(self)  # must be called before checking for matrices in database because this function executes the column simplification
        start_time = time.time()
        if brute_force:
            perform_brute_force_calculation(self)
        else:   # execute quicksolve algorithm
            get_all_marble_solutions(self)
        self.SNS_calculation_time = time.time() - start_time

    def calc_matrix_parameters_num(self, use_permutation_analysis):
        self.S_num = calc_segregation(self, "num")
        self.Y_num = calc_imbalance(self, "num", use_permutation_analysis)

    def calc_matrix_parameters_tot(self):
        self.S_tot = calc_segregation(self, "tot")
        self.Y_tot = calc_imbalance(self, "tot")

    def generate_output(self, full_calculation_time):
        write_CN_to_dict(self)
        write_ECN_column_dict(self)
        start_time = time.time()
        compare_matrices(self, "ECN")
        self.a_tot_element_specific = simplify_to_elementspecific(self, self.a_tot_ECN)
        self.a_num_element_specific = simplify_to_elementspecific(self, self.a_num_ECN)
        compare_matrices(self, "element_specific")
        self.real_structure_ECN_is_solution = check_if_real_structure_is_solution(self)
        self.real_structure_element_specific_is_solution = check_if_real_structure_is_solution(self, element_specific=True)
        if self.perform_brute_force_calculation:
            if self.parameter_to_be_minimized_in_brute_force == "imbalance_with_ranking" or self.parameter_to_be_minimized_in_brute_force == "segregation_with_ranking":
                self.ranking_of_a_tot_in_histogram, self.normalized_ranking_of_a_tot_in_histogram = get_ranking_of_a_tot(self)
        self.full_calculation_time = full_calculation_time + time.time() - start_time
        write_output(self)

    def generate_shortened_output(self, full_calculation_time):
        start_time = time.time()
        self.full_calculation_time = full_calculation_time + time.time() - start_time
        write_output(self)

    def write_error_output(self):
        write_output(self)
