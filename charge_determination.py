import numpy as np
import pandas as pd
import re                           # regular expressions for whitespace removal
import itertools                    # for calculating all possible permutations
from matrix_generation import get_anions

def get_chem_formula(filename):
    """
    Function to retrieve the chemical formula from the CIF and add it to the Structure object.
    return: Chemical formula with whitespaces between all element number combinations.
    """

    lookup = "_chemical_formula_sum"
    try:
        with open("input/" + filename + ".cif", encoding="utf8") as f:   # get the line and the linenumber
            for num, line in enumerate(f, 1):
                if lookup in line:
                    break
    except UnicodeDecodeError:      # necessary for CIFs containing Umlaute (e.g. CIFs from PCD with "Universität")
        with open("input/" + filename + ".cif", encoding="windows-1252") as f:   # get the line and the linenumber
            for num, line in enumerate(f, 1):
                if lookup in line:
                    break

    # get the chemical formula
    formula = line.strip(lookup).strip().strip("'")     # remove unnecessary characters
    formula_split = formula.split()

    # the formula should already be ordered alphabetically if no C or H are contained, but just in case we sort it anyway
    formula_without_dots = formula.replace(".", "")
    formula_without_numbers = re.sub(r'[0-9]+', '', formula_without_dots)
    formula_without_numbers_split = formula_without_numbers.split()
    formula_without_numbers_split = [(item, idx) for idx, item in enumerate(formula_without_numbers_split)]     # add index
    formula_without_numbers_split.sort()
    ordered_indices = [sublist[1] for sublist in formula_without_numbers_split]
    ordered_formula = [formula_split[index] for index in ordered_indices]

    return " ".join(ordered_formula)


class MyElement(object):
    def __init__(self, element_symbol, chemical_index, most_common_os, less_common_os):
        self.element_symbol = element_symbol
        self.chemical_index = chemical_index
        self.most_common_os = most_common_os
        self.less_common_os = less_common_os
        self.charge_sign = "u"
        self.charge = None


def get_composition(struct):
    """
    Function to create the chemical composition (with oxidation state information) as a list of MyElement objects.
    :param struct: Structure object.
    :return: List of MyElement objects.
    """
    # read df containing the oxidation states
    common_os_df = pd.read_pickle("common_oxistates_df/common_os_df.pkl")

    chem_composition = []

    def create_element(element_symbol, chemical_index):
        if (element_symbol == "D") or (element_symbol == "T"):  # common_os_df does not recognize D and T as elements
            element_symbol = "H"
        elif element_symbol == "M":
            struct.error_or_warning(True, "Error: Unknown chemical element.")
        most_common_os = common_os_df[common_os_df["atomic_symbol"] == element_symbol]["most_common_os"].tolist()[0]
        less_common_os = common_os_df[common_os_df["atomic_symbol"] == element_symbol]["less_common_os"].tolist()[0]
        myElement = MyElement(element_symbol, chemical_index, most_common_os, less_common_os)
        chem_composition.append(myElement)

    formula = struct.chemical_formula
    chem_list = formula.split()  # split into list of elements + chemical indices --> in cif there are always whitespaces inbetween, which we can use to split the string

    for chem in chem_list:
        elem = re.sub(r'[0-9.]+', '', chem)
        number = re.sub(r'[a-zA-Z]+', '', chem)
        if len(number) > 0:
            create_element(elem, float(number))
        else:
            create_element(elem, 1)

    return chem_composition


def input_charges_from_file(Struct):
    """
    This function is executed if charge_determination_method is set to "charges_file".
    """
    # input charges from file
    charges_df = pd.read_csv("input/" + Struct.filename + ".charges", sep="\s+")
    if "element" in charges_df.columns:     # if user supplied only chemical element and no sitelabel
        charges_dict = charges_df.set_index("element").T.to_dict("list")
        for elem in Struct.composition:
            charge = charges_dict[elem.element_symbol][0]
            elem.charge = charge
            if charge == 0:
                Struct.error_or_warning(False, "Warning: The combinations contains an element with an oxidation state of 0.")
            elif charge > 0:
                elem.charge_sign = "p"
            elif charge < 0:
                elem.charge_sign = "n"
    elif "sitelabel" in charges_df.columns:
        charges_dict = charges_df.set_index("sitelabel").T.to_dict("list")
        for atom in Struct.atoms:
            try:
                atom.charge = charges_dict[atom.site_label][0]
                if atom.charge == 0:
                    Struct.error_or_warning(False, "Warning: The combinations contains an element with an oxidation state of 0.")
                elif atom.charge > 0:
                    atom.charge_sign = "p"
                elif atom.charge < 0:
                    atom.charge_sign = "n"
            except KeyError:
                Struct.error_or_warning(True, "Error: Charge for atom " + atom.site_label + " not found in charges file.")


def all_atoms_already_have_charges(Struct):
    """
    Check whether all atoms in the structure already have charges. If not, return False.
    """
    for atom in Struct.atoms:
        if atom.charge is None:
            return False
    return True


def input_charges_from_cif(Struct):
    """
    This function is executed if charge_determination_method is set to "cif_file".
    """
    # read pymatgen structure object and get charges for each element
    sitelabels = []
    charges = []
    for site in Struct.pymatgen_struct_obj:
        sitelabels.append(site.as_dict()["label"])
        for species in site.as_dict()["species"]:   # this only works if there are no unordered sites!
            charges.append(species["oxidation_state"])

    # convert to dict
    charges_dict = dict(zip(sitelabels, charges))

    # add to Struct.atoms
    for atom in Struct.atoms:
        atom.charge = charges_dict[atom.site_label]
        if atom.charge == 0:
            Struct.error_or_warning(False, "Warning: The combinations contains an element with an oxidation state of 0.")
        elif atom.charge > 0:
            atom.charge_sign = "p"
        elif atom.charge < 0:
            atom.charge_sign = "n"


def find_charge_neutral_combination(chem_composition, zero_error, use_less_common_os_for):
    """
    This function tries to find charge neutral products using the oxidation states listed in common_oxistates_df.pkl.
    The values in common_oxistates_df are taken from:
    Greenwood, N. N., Earnshaw, A. (1997). Chemistry of the Elements, 2nd ed., Amsterdam: Elsevier.
    :param chem_composition: Composition object of Struct.composition.
    :param use_less_common_os_for: List of elements for which the less_common_os shall be considered as well.
    """
    oxidationStatesList = []
    for elem in chem_composition:
        if elem.element_symbol not in use_less_common_os_for:
            oxidationStatesList.append(elem.most_common_os)
        else:
            oxidationStatesList.append(elem.most_common_os + elem.less_common_os)
    permutations = list(itertools.product(*oxidationStatesList))  # get all possible permutations

    neutralProducts = []
    for i in range(len(permutations)):  # get the charge sum by multiplying the oxidation states with their chemical indices
        product = 0
        for j in range(len(permutations[i])):
            product = product + permutations[i][j] * chem_composition[j].chemical_index
        if abs(product) <= zero_error:  # if charge neutral --> add the index in the permutation list to a new results list
            neutralProducts.append(permutations[i])

    return neutralProducts


def calc_charges(Struct, zero_error):
    """
    Function to calculate the specific charges of the elements. Also assigns charge sign property.
    :param Struct: Structure object.
    :return: None.
    """
    # generate combinations of elements for which less_common_os shall be used
    chem_composition = Struct.composition
    composition = [elem.element_symbol for elem in chem_composition]
    combination_list = []
    for i in range(len(composition) + 1):  # this includes a len of 0 and therefore [()]
        combination_list.extend(list(itertools.combinations(composition, i)))

    for combination in combination_list:
        neutralProducts = find_charge_neutral_combination(chem_composition, zero_error, combination)
        if neutralProducts:
            break

    if len(neutralProducts) == 0:
        Struct.error_or_warning(False, "Warning: No charge neutral formula found!")

    if len(neutralProducts) > 1:
        Struct.error_or_warning(False, "Warning: Multiple charge neutral formulas, different anion/cation combinations possible!")

    if len(neutralProducts) >= 1:
        for i in range(len(neutralProducts[0])):  # generate elem_ind_charge list
            chem_composition[i].charge = neutralProducts[0][i]
            if neutralProducts[0][i] == 0:
                Struct.error_or_warning(False, "Warning: The combinations contains an element with an oxidation state of 0.")

        # add charge signs to MyElements
        for elem in chem_composition:
            if elem.charge > 0:
                elem.charge_sign = "p"
            if elem.charge < 0:
                elem.charge_sign = "n"


def recalculate_charge_signs(chem_composition):
    """
    Function to retrieve the charge signs if undefined after calc_charges. Only uses the most common oxidation states.
    :param chem_composition: Composition as list of MyElement objects.
    :return: None.
    """
    # check which ions are cations and which are anions
    # if all elements have either only positive or only negative values --> no need for further calculations
    positive_and_negative = 0     # counter for atomic species with positive and negative oxidation states
    only_positive = 0
    only_negative = 0
    anion_or_cation = []
    for elem_in_comp in chem_composition:   # check whether one element has positive AND negative values
        states = elem_in_comp.most_common_os
        maximum = np.max(states)
        minimum = np.min(states)
        if (maximum > 0) and (minimum < 0):       # positive and negative values --> things get complicated
            positive_and_negative = positive_and_negative + 1
        if (maximum >= 0) and (minimum >= 0):     # only positive values --> cation
            elem_in_comp.charge_sign = "p"
            only_positive = only_positive + 1
        if (maximum <= 0) and (minimum <= 0):
            elem_in_comp.charge_sign = "n"
            only_negative = only_negative + 1     # count anions
        anion_or_cation.append(elem_in_comp.charge_sign)

    # if one element can have positive and negative values --> try to assign charge by logic
    if positive_and_negative == 1:
        if only_negative == 0:
            for elem_in_comp in chem_composition:
                if elem_in_comp.charge_sign == "u":
                    elem_in_comp.charge_sign = "n"
                    break

        if only_positive == 0:
            for elem_in_comp in chem_composition:
                if elem_in_comp.charge_sign == "u":
                    elem_in_comp.charge_sign = "p"
                    break


def write_charges_to_atoms(Struct):
    """
    Function to write the calculated charges and charge signs from MyElements to the atom objects.
    :param Struct: Structure object.
    :return: None.
    """
    for atom in Struct.atoms:
        for my_element in Struct.composition:
            if atom.atomtype == my_element.element_symbol:
                atom.charge_sign = my_element.charge_sign
                atom.charge = my_element.charge


def check_for_different_anions(Struct):
    """
    Check whether the structure contains anions of different species or charge.
    :param Struct: Structure object.
    :return: None.
    """
    anions = get_anions(Struct)
    anion_atomtypes = [anion.atomtype for anion in anions]
    anion_charges = [anion.charge for anion in anions]

    if len(set(anion_atomtypes)) > 1:
        Struct.contains_multiple_anion_species = True
    else:
        Struct.contains_multiple_anion_species = False

    if len(set(anion_charges)) > 1:
        Struct.contains_multiple_anion_charges = True
    else:
        Struct.contains_multiple_anion_charges = False


def contains_wrong_charges(composition):
    """
    Check the elements contained in the composition attribute for unknown charges.
    :param composition: List of myelement objects.
    :return: True if unknown charges, false if not.
    """
    charge_signs = [x.charge_sign for x in composition]
    if ("u" in charge_signs) or ("p" not in charge_signs) or ("n" not in charge_signs):
        return True

    return False


def elements_in_formula_and_sites_agree(Struct):
    """
    Compare the elements contained in the chemical formula with the crystallographic positions. This is necessary because
    the program will otherwise crash for partially determined structures (e.g. only heavy atom positions were determined).
    End the calculation if an element is missing.
    :param Struct: Structure object.
    """
    formula_elements = [myelement.element_symbol for myelement in Struct.composition]
    sites_elements = ["H" if (atom.atomtype == "D") or (atom.atomtype == "T") else atom.atomtype for atom in Struct.atoms]
    for formula_element in formula_elements:
        if formula_element not in sites_elements:
            Struct.error_or_warning(True, "Error: Atom from chemical formula is missing in crystallographic sites. Probably only partially determined structure.")
