import copy
import itertools
from pymatgen.io.cif import CifParser
import re
import warnings     # necessary to suppress pymatgen warnings regarding primitive cells --> pymatgen does not use primitive cells as default anymore!
warnings.filterwarnings("ignore", category=UserWarning)

def importCIF(Struct, filename, filepath):
    """
    Generate unit cell from CIF data. Atom list of class is updated automatically.
    Old version: Lattice matrix is returned. ("return" is necessary because otherwise I'd need to call the function
    explicitly in the struct __init__ and therefore define the function as a class method.)
    :return: None.
    """
    # import structure into pymatgen
    structure_name = filepath + filename
    try:
        parser = CifParser(structure_name + ".cif")
        structure = parser.parse_structures()[0]
    except ValueError:
        Struct.error_or_warning(True, "Error: Pymatgen parse error (Invalid CIF file with no structures).")
    Struct.pymatgen_struct_obj = structure

    # retrieve atomic information for atoms of original cell
    id_counter = 1
    for s in structure:
        coordinates = s.coords    # cartesian coordinates
        try:
            species = re.sub(r'[^a-zA-Z]+', "", s.specie.as_dict()["element"])    # necessary e.g. for "Zr4+"
            Struct.create_atom(id_counter, species, coordinates, True, 1, [])
            id_counter += 1
        except AttributeError:          # for occ != 1 (unordered sites)
            species_dict = s.species.as_dict()
            shares_pos_with = list(range(id_counter, id_counter + len(species_dict)))
            for key in species_dict:
                shares_pos_with_new = copy.deepcopy(shares_pos_with)
                shares_pos_with_new.remove(id_counter)
                Struct.create_atom(id_counter, re.sub(r'[^a-zA-Z]+', "", key), coordinates, True, species_dict[key], shares_pos_with_new)
                id_counter += 1

    # add site labels to atoms
    for index, site in enumerate(structure):
        Struct.atoms[index].site_label = site.as_dict()["label"]

    # gather box dimensions
    Struct.lattice_matrix = structure.lattice.as_dict()["matrix"]


def expand_unit_cell(Struct):
    """
    Expand atoms into 3x3 supercell.
    :param Struct: Structure object.
    :return: None.
    """
    # step 1: expand unit cell into a 3x3 original_cell
    j_counter = 1
    trip = [1, -1, 0]  # each value can either be +, - or 0 for a 3x3 expansion
    expand = list(itertools.product(trip, repeat=3))  # get all possible 27 permutations for a 3x3 expansion
    expand.remove((0, 0, 0))   # remove the (0, 0, 0) element since it already exists
    expand = [list(elem) for elem in expand]  # convert list of tuples to list of lists

    # make a copy of the expand list and set all values to zero
    expand_full = copy.deepcopy(expand)
    for i in range(len(expand_full)):
        for j in range(len(expand_full[i])):
            expand_full[i][j] = 0

    # fill in the actual box dimensions --> only the orthogonal components of the axis!
    for i in range(len(expand)):
        for j in range(len(expand[i])):
            expand_full[i][j] = expand[i][j] * Struct.lattice_matrix[j][j]

    # account for the non-orthogonal axis --> axis with components in multiple directions (e.g. for monoclinic systems)
    for i in range(len(expand)):  # iterate over the different permutations
        for j in range(len(expand[i])):  # iterate over the different x, y and z components of the permutations
            for k in range(3):  # iterate over the different x, y and z components of the sys.box axis
                if k != j:  # do not execute for the normal x, y and z directions as they were already added
                    expand_full[i][k] = expand_full[i][k] + expand[i][j] * Struct.lattice_matrix[j][k]

    for i in range(len(Struct.atoms)):  # iterate over all atoms
        for j in range(len(expand)):  # iterate over all possible expansion directions (26 for 3x3 expansion)
            atom_pos = copy.deepcopy(Struct.atoms[i].pos)
            for k in range(len(expand[j])):  # iterate over x, y, z coordinates
                atom_pos[k] = atom_pos[k] + expand_full[j][k]
            Struct.create_atom(Struct.atoms[i].id, Struct.atoms[i].atomtype, atom_pos, False, Struct.atoms[i].occ, Struct.atoms[i].shares_pos_with, charge_sign=Struct.atoms[i].charge_sign, charge=Struct.atoms[i].charge)
        j_counter = j_counter + j + 1
