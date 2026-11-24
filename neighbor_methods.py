import numpy as np
import math
import pandas as pd
from matrix_generation import get_cations, get_anions
from pymatgen.analysis.chemenv.coordination_environments.coordination_geometry_finder import LocalGeometryFinder, LightStructureEnvironments
from pymatgen.analysis.chemenv.coordination_environments.chemenv_strategies import SimplestChemenvStrategy
import pymatgen.analysis.local_env

def calcDistances(atoms, limit, types_of_neighbors):
    """
    Method for finding all distances between all atoms of the unit cell to all atoms in the 3x3 supercell. Only calculates distances for atoms of original unit cell.
    :param atoms: All atom objects in the 3x3 supercell.
    :param limit: Value in Angstrom to which distances are calculate. Not equal to cutoff value.
    :param types_of_neighbors: OC = Opposite Charge, ALL = ALL atoms, DS = Different Species.
    return: None.
    """
    for atom1 in atoms:             # iterate through all atoms of the first shell
        if atom1.original_cell:     # only for atoms of the original unit cell
            distances = []
            ids = []
            for atom2 in atoms:     # iterate through all atoms of first and second shell and calculate all distances to all other atoms
                a = atom1.pos[0] - atom2.pos[0]
                b = atom1.pos[1] - atom2.pos[1]
                c = atom1.pos[2] - atom2.pos[2]
                distance = math.sqrt(a ** 2 + b ** 2 + c ** 2)
                if (atom1.id != atom2.id) and (atom1.id not in atom2.shares_pos_with):   # check that atoms are not on same site
                    # check for distance and neighbor type --> different charge, different atom or all
                    if distance < limit:
                        if types_of_neighbors == "ALL":
                            distances.append(distance)
                            ids.append(atom2.id)

                        if types_of_neighbors == "DS":
                            if atom1.atomtype != atom2.atomtype:
                                distances.append(distance)
                                ids.append(atom2.id)

                        if types_of_neighbors == "OC":
                            if atom1.charge_sign != atom2.charge_sign:
                                distances.append(distance)
                                ids.append(atom2.id)

            # sort distances and ids by distances
            distances, ids = (list(t) for t in zip(*sorted(zip(distances, ids))))

            atom1.neighbor_distances = distances
            atom1.neighbor_ids = ids


def check_for_ions_with_same_charge_within_coordination_sphere(Struct):
    """
    Check whether an ion of the same charge exists within any coordination sphere. Needs to be called before removing
    the supercell atoms. If yes the neighboring types of the neighboring atoms are returned in separate lists for
    anions and cations. If the neighboring atom with the same charge is also contained in the neighbor_list (due to
    the neighbor calculation being executed with "ALL") an SNS calculation is not possible and the program is exited.
    :param Struct: Structure object.
    """
    # check for fatal cation-cation coordination (contained in neighbors list)
    for atom1 in Struct.atoms:
        if atom1.original_cell:
            for atom2 in Struct.atoms:
                if (atom1.id != atom2.id) and (atom2.id in atom1.neighbor_ids) and (atom1.charge_sign == atom2.charge_sign):
                    Struct.error_or_warning(True, "Error: Same charge coordination! Coordination Number Rule cannot be applied.")

    # check for not fatal cation-cation coordination (not contained in neighbors list)
    cation_neighboring_cation_list = []
    anion_neighboring_anion_list = []
    max_distance_list = []
    for atom1 in Struct.atoms:
        if atom1.original_cell:  # only for atoms of the original unit cell
            if len(atom1.neighbor_distances) > 0:   # if neighbors exist
                max_distance = max(atom1.neighbor_distances)
                max_distance_list.append(max_distance)
                for atom2 in Struct.atoms:     # iterate through all atoms of first and second shell and calculate all distances to all other atoms
                    a = atom1.pos[0] - atom2.pos[0]
                    b = atom1.pos[1] - atom2.pos[1]
                    c = atom1.pos[2] - atom2.pos[2]
                    distance = math.sqrt(a ** 2 + b ** 2 + c ** 2)
                    if (atom1.id != atom2.id) and (atom1.id not in atom2.shares_pos_with) and (atom1.charge_sign == atom2.charge_sign) and (distance <= max_distance):  # check for same charge ion within coordination sphere
                        if (atom1.charge_sign == "p") and (atom2.charge_sign == "p"):
                            cation_neighboring_cation_list.append([atom1.atomtype, atom2.atomtype, distance])
                        if (atom1.charge_sign == "n") and (atom2.charge_sign == "n"):
                            anion_neighboring_anion_list.append([atom1.atomtype, atom2.atomtype, distance])

    # write to Struct when lists are not empty
    if cation_neighboring_cation_list:
        Struct.cation_neighboring_cation = cation_neighboring_cation_list
    if anion_neighboring_anion_list:
        Struct.anion_neighboring_anion = anion_neighboring_anion_list

    # also print the longest cation-anion distance
    try:
        Struct.longest_cation_anion_distance = max(max_distance_list)
    except ValueError:      # if no atom has any neighbors
        Struct.error_or_warning(True, "Error: No atom in the structure has any neighbor.")


def get_max_CN_without_same_charge_neighbors(atom, Struct):
    """
    Get maximum CN without having neighbors with the same charge sign.
    """
    # find closest neighbor of same charge
    for index, neighbor_id in enumerate(atom.neighbor_ids):
        if Struct.atoms[neighbor_id - 1].charge_sign == atom.charge_sign:
            return index


def findLargestGap(atom, Struct, reciprocal=False):
    """
    Method for finding the largest gap in the list of distances. Based on
    Brunner, G. O. (1977). Acta Cryst. A33, 226–227.
    :param all_distances: List of all distances.
    :param Struct: Structure object.
    return: index of the element right after biggest gap in the list
    """
    all_distances = atom.neighbor_distances

    if Struct.same_charge_cutoff:       # check if same_charge_cutoff should be applied
        max_CN = get_max_CN_without_same_charge_neighbors(atom, Struct)
        if max_CN:  # if only one cation exists sometimes no max_CN can be calculated cause there are no same charge neighbors
            all_distances = all_distances[:max_CN + 1]      # + 1 because the gap must include this atom (otherwise the last gap would be one gap too far to the left)

    if reciprocal:
        all_distances_reciprocal = [1 / distance for distance in all_distances]

    # step 1: calculate all gaps between following distances
    gaps = []
    for ii in range(len(all_distances) - 1):
        if (all_distances[ii] > Struct.gap_limit) and (all_distances[ii + 1] > Struct.gap_limit):  # if both start and end value of gap > limit (3.0 A) don't use that gap
            break
        if reciprocal:
            gaps.append(all_distances_reciprocal[ii] - all_distances_reciprocal[ii + 1])    # Attention: Must be the other way round than for the normal largest gap!
        else:
            gaps.append(all_distances[ii + 1] - all_distances[ii])

    # check whether gap_limit is too high and no neighbors can be found
    if len(gaps) == 0:
        Struct.error_or_warning(False, "Warning: No gaps were found. You might want to choose a higher gap_limit.")
        return 0

    # step 2: find the index of the biggest gap --> number of atoms is index + 1
    max_gap_indices = np.argsort(gaps)[::-1]        # return sorted indices in descending order

    # step 3: check whether the resulting CN is within the range given by LG_min_CN and LG_max_CN
    max_gap = None
    for index in max_gap_indices:
        if ((index + 1) >= Struct.lg_min_cn) and ((index + 1) <= Struct.lg_max_cn):
            max_gap = index
            break
    if not max_gap:
        Struct.error_or_warning(True, "Error: No CN found that is higher/lower than the desired LG_min_CN/LG_max_CN limit.")

    # step 4: calculate confidence of largest gap by comparing with second-largest gap
    max_gap_value = gaps[max_gap]
    second_best_index = None
    min_difference = None
    for i, gap in enumerate(gaps):
        if (i != max_gap) and ((i + 1) >= Struct.lg_min_cn) and ((i + 1) <= Struct.lg_max_cn):
            difference = abs(max_gap_value - gap)
            if not min_difference:
                min_difference = difference
            else:
                if difference < min_difference:
                    min_difference = difference
                    second_best_index = i

    if second_best_index:
        temp_LG_confidence = 1 - (gaps[second_best_index] / gaps[max_gap])
    else:      # only one gap found
        temp_LG_confidence = 1
    if (Struct.LG_confidence is None) or (temp_LG_confidence < Struct.LG_confidence):
        Struct.LG_confidence = temp_LG_confidence

    return max_gap + 1


def update_anion_coordinations_to_match_cation_coordinations(Struct):
    """
    Update the anion coordinations to match the coordination of the cations. This prevents a disagreement of the
    coordination sums which would cause wrongly determined coordination matrices.
    :param Struct: Structure object.
    """
    for anion in get_anions(Struct):
        anion.neighbor_ids = []
        anion.neighbor_distances = []
        for cation in get_cations(Struct):
            for i in range(len(cation.neighbor_ids)):
                if cation.neighbor_ids[i] == anion.id:
                    anion.neighbor_ids.append(cation.id)
                    anion.neighbor_distances.append(cation.neighbor_distances[i])


def calc_fixed_cutoff_CN(neighbor_distances, cutoff):
    """
    Calculate the CN with a fixed cutoff distance.
    :return: CN.
    """
    for i in range(len(neighbor_distances)):
        if neighbor_distances[i] > cutoff:
            return i    # not necessary to -1 because we start counting at 0


def input_cutoffs_from_file(Struct):
    """
    Generates a dict of the chemical element/sitelabel and the cutoff value (in A) to be used.
    """
    cutoffs_df = pd.read_csv("input/" + Struct.filename + ".cutoffs", sep="\s+")
    cutoffs_dict = cutoffs_df.set_index("element_or_sitelabel").T.to_dict("list")
    for key, value in cutoffs_dict.items():     # convert values from lists to single values
        cutoffs_dict[key] = value[0]

    return cutoffs_dict


def calcNeighbors(Struct, method):
    """
    Method for updating the distances list to remove all distances to not neighboring atoms. The CN is added as an
    instance attribute to the atom objects. Anion coordination is calculated using the largest gap from cations to maximize symmetry.
    return: None.
    """
    if method == "file":
        try:
            cutoffs_dict = input_cutoffs_from_file(Struct)
        except FileNotFoundError:
            Struct.error_or_warning(True, "Error: No cutoff file available.")

    # only apply to cations first
    max_cat_distances = []
    for atom in Struct.atoms:
        if atom.original_cell and (atom.charge_sign == "p"):
            if method == "LG":
                coordination_number = findLargestGap(atom, Struct)
            elif method == "LG_reciprocal":
                coordination_number = findLargestGap(atom, Struct, reciprocal=True)
            elif isinstance(method, float):
                coordination_number = calc_fixed_cutoff_CN(atom.neighbor_distances, Struct.neighbor_calculation_method)
            elif method == "file":
                try:    # try to import with site_label
                    coordination_number = calc_fixed_cutoff_CN(atom.neighbor_distances, cutoffs_dict[atom.site_label])
                except KeyError:    # if site_label fails try with element symbol
                    try:
                        coordination_number = calc_fixed_cutoff_CN(atom.neighbor_distances, cutoffs_dict[atom.atomtype])
                    except KeyError:
                        Struct.error_or_warning(True, "Error: Incomplete cutoff file.")
            atom.neighbor_distances = atom.neighbor_distances[:coordination_number]
            atom.neighbor_ids = atom.neighbor_ids[:coordination_number]
            # append the maximal distances for the cations to a list
            if len(atom.neighbor_distances) > 0:    # ignore atoms that do not have neighbors
                max_cat_distances.append(atom.neighbor_distances[len(atom.neighbor_distances) - 1])

    if Struct.update_anion_coordinations_to_match_cations:
        update_anion_coordinations_to_match_cation_coordinations(Struct)

    # add the CN to the atom class
    for atom in Struct.atoms:
        atom.CN = len(atom.neighbor_ids)


def add_distances_to_atoms(Struct):
    """
    Calculates the distances from the given neighbor_ids and adds them to the atom objects.
    """
    # add the distances to the atom class
    for atom1 in Struct.atoms:
        distances_list = []
        for neighbor_id in atom1.neighbor_ids:   # neighbor_id - 1 because my ids are 1 based and not 0 based
            for atom2 in Struct.atoms:          # find the shortest distance of all Struct.atoms with the correct ID
                if atom2.id == neighbor_id:
                    a = atom1.pos[0] - atom2.pos[0]
                    b = atom1.pos[1] - atom2.pos[1]
                    c = atom1.pos[2] - atom2.pos[2]
                    distance = math.sqrt(a ** 2 + b ** 2 + c ** 2)
                    distances_list.append(distance)
            if len(distances_list) > 0:     # when no neighbors are found the list stays empty
                atom1.neighbor_distances.append(min(distances_list))


def calc_neighbors_chemenv(Struct):
    """
    Calculate the neighbors based on the ChemEnv algorithm using the SimplestChemenvStrategy. The algorithm is based
    on voronoi partition and is described here:
    Waroquiers, D. A., George, J., Horton, M., Schenk, S., Persson, K. A., Rignanese, G.-M., Gonze, X., Hautier, G.
    (2020). Acta Cryst. B76, 683–695.

    """
    # set up the local geometry finder
    lgf = LocalGeometryFinder()
    lgf.setup_structure(structure=Struct.pymatgen_struct_obj)

    # Get the StructureEnvironments
    se = lgf.compute_structure_environments(maximum_distance_factor=1.41, only_cations=False)
    strategy = SimplestChemenvStrategy(distance_cutoff=1.4, angle_cutoff=0.3, additional_condition=1)   # additional_condition=1 means only anion-cation bonds
    lse = LightStructureEnvironments.from_structure_environments(strategy=strategy, structure_environments=se)
    lse_dict = lse.as_dict()

    # create a dict with nbs_site to isite
    ## create a list with the "index" parameters
    ids = []
    for key in lse_dict["all_nbs_sites"]:
        ids.append(key["index"] + 1)    # +1 because my ids start with 1 and not with 0

    ## create the dict with the nbs_site_indices
    nbs = list(range(len(ids)))
    nbs_ids_dict = dict(zip(nbs, ids))

    # add the neighbor_ids to Struct.atoms
    for i, value in enumerate(lse_dict["neighbors_sets"]):
        for nbs_index in value[0]["all_nbs_sites_indices"]:
            Struct.atoms[i].neighbor_ids.append(nbs_ids_dict[nbs_index])

    # add the distances to the atom class
    add_distances_to_atoms(Struct)

    # update anion coordination if necessary
    if Struct.update_anion_coordinations_to_match_cations:
        update_anion_coordinations_to_match_cation_coordinations(Struct)

    # add the CN to the atom class
    for atom in Struct.atoms:
        atom.CN = len(atom.neighbor_ids)


def validate_neighbor_ids(atoms):
    """
    This function checks whether all the listed neighbor_ids still exist. This is important when multiple unordered
    sites are combined into a single one. This causes gaps in the IDs. If an external method for CN determination (e. g.
    chemenv or localenv) is applied which uses different indices this will cause problems.
    """
    # get list of all existing IDs
    id_list = [atom.id for atom in atoms if atom.original_cell]

    # create a dict with the corrected IDs that take the gaps into account
    missing_values_dict = {}        # dict than contains all old IDs as keys and the corrected IDs as values
    for index, id in enumerate(id_list):
        missing_values_dict[index + 1] = id     # +1 because I already added +1 to the site_indices to convert them to my IDs

    for atom in atoms:
        for i in range(len(atom.neighbor_ids)):
            atom.neighbor_ids[i] = missing_values_dict[atom.neighbor_ids[i]]


def calc_neighbors_localenv(Struct, localenv_method):
    """
    Calc neighbors using the localenv module implemented in Pymatgen and described in:
    Pan, H., Ganose, A. M., Horton, M., Aykol, M., Persson, K. A., Zimmermann, N. E. R., Jain, A. (2021)
    Inorg. Chem. 60, 1590−1603.
    """
    nn_method = getattr(pymatgen.analysis.local_env, localenv_method)()     # the additional "()" is necessary because I'm getting a function and not a simple variable
    all_nn_info = nn_method.get_all_nn_info(Struct.pymatgen_struct_obj)

    # Since localenv uses the site_indices from pymatgen the order of the atoms is the same as in my Structure object
    # add the neighbor IDs (careful +1 because my IDs start with 1)
    for i, all_neighbors_for_site in enumerate(all_nn_info):        # iterate over atoms
        for site_info in all_neighbors_for_site:                    # iterate over all neighbors for site
            Struct.atoms[i].neighbor_ids.append(site_info["site_index"] + 1)

    # search for incorrect IDs due to unordered sites and correct them
    validate_neighbor_ids(Struct.atoms)

    # add the distances to the atom class
    add_distances_to_atoms(Struct)

    # update anion coordination if necessary
    if Struct.update_anion_coordinations_to_match_cations:
        update_anion_coordinations_to_match_cation_coordinations(Struct)

    # add the CN to the atom class
    for atom in Struct.atoms:
        atom.CN = len(atom.neighbor_ids)


def remove_supercell_atoms(atoms):
    """
    Function to remove all supercell atoms.
    :param atoms: MyAtom objects.
    :return: None.
    """
    indices_to_remove = []
    for i in range(len(atoms)):
        if not atoms[i].original_cell:
            indices_to_remove.append(i)

    # start with index removal at end of list to make sure that the removal does not change the indices
    indices_to_remove.sort(reverse=True)
    for index in indices_to_remove:
        atoms.pop(index)


def sort_atoms(atoms):
    """
    Sort atoms (and change their IDs) alphabetically by their element symbol (the same way the ICSD does it) and (if multiple CNs for the same
    element) by their CN in ascending order. Alphabetical sort also means that the order stays the same when np.unique is used.
    :param atoms: Atom objects.
    :return: Sorted atom objects.
    """
    # create nested list with element symbol and coordination number
    type_CN_indexbefore = []
    for i in range(len(atoms)):
        type_CN_indexbefore.append([atoms[i].atomtype, atoms[i].CN, i])

    # sort by element symbol
    type_CN_indexbefore.sort()

    # sort elements with same symbol by CN --> create sublists for elements with same element symbol, sort these by CN and add them back together
    ordered_list = []
    i = 0
    while i < len(type_CN_indexbefore):
        sublist = []
        while True:
            if i == len(type_CN_indexbefore) - 1:
                sublist.append(type_CN_indexbefore[i])
                break
            if type_CN_indexbefore[i][0] != type_CN_indexbefore[i + 1][0]:
                sublist.append(type_CN_indexbefore[i])
                break
            sublist.append(type_CN_indexbefore[i])
            i += 1
        sublist.sort(key=lambda x: x[1])
        ordered_list += sublist
        i += 1

    # change order of atoms (but not IDs yet) --> keep in mind: the last value in ordered_list is an index not an ID!
    sorted_atoms = []
    for element in ordered_list:
        sorted_atoms.append(atoms[element[2]])

    # make a dict of old and new IDs and then change all atom IDs (also the neighbor_IDs)
    # I cannot do this before I calculate the neighbors because I need the CN to sort in the first place
    old_order = [x.id for x in sorted_atoms]
    new_order = list(range(1, len(old_order) + 1))
    order = dict(zip(old_order, new_order))

    for atom in sorted_atoms:
        atom.id = order[atom.id]
        for i in range(len(atom.neighbor_ids)):     # need to access by index cause I cannot change the value of the iterable if done normally
            atom.neighbor_ids[i] = order[atom.neighbor_ids[i]]
        for i in range(len(atom.shares_pos_with)):
            atom.shares_pos_with[i] = order[atom.shares_pos_with[i]]

    return sorted_atoms


def check_for_CN_0(Struct):
    """
    Check whether the calculated coordination number is 0 for any atom and raise a warning if yes. This might be the
    case for polyanionic/-cationic structures.
    :param Struct: Struct.
    :return: None.
    """
    species_with_CN_0 = []
    for atom in Struct.atoms:
        if atom.CN == 0:
            species_with_CN_0.append(atom.atomtype)
            if atom.charge_sign == "p":
                Struct.error_or_warning(True, "Error: Atom of type " + atom.atomtype + " has a coordination number of 0.")

    if len(species_with_CN_0) > 0:
        Struct.error_or_warning(False, "Warning: Atom(s) of the following species have a coordination number of 0: " + str(species_with_CN_0))
