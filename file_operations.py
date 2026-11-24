from os import listdir, unlink
from os.path import isfile, join
import configparser
import ast

def reset_output_files():
    """
    Reset all output files and prepare for new program start.
    :return: None.
    """
    # delete all files in the output directory
    for name in listdir("output"):
        path = join("output", name)
        unlink(path)


def get_files(directory, extension):
    """
    Retrieve all CIF files in input directory.
    :param directory: Directory to retrieve input files from (e.g. "input/").
    :param extension: File extension without "." (e.g. "cif").
    :return: List of filenames with desired file extension ending.
    """
    all_files = [f.rstrip(extension).rstrip(".") for f in listdir(directory) if isfile(join(directory, f)) and f.endswith("." + extension)]
    return all_files


def parse_config(filename):
    """
    Parse the config.ini file and return a dictionary with all parameters and values.
    :return: Dictionary of config parameters.
    """
    parser = configparser.ConfigParser()
    with open(filename) as stream:
        parser.read_string("[top]\n" + stream.read())   # necessary to support section-less config file
        parser.read_file(stream)

    # convert to correct datatypes and set values
    keys = []
    values = []
    for key, value in parser.items("top"):
        try:
            item = ast.literal_eval(value)
        except ValueError:  # if normal string
            item = value
        keys.append(key)
        values.append(item)

    return dict(zip(keys, values))


def read_config(Struct):
    """
    Read config.ini file and set structure attributes.
    :param Struct: Structure object.
    :return: None.
    """
    parameters_dict = parse_config("config.ini")
    for key, value in parameters_dict.items():
        setattr(Struct, key, value)


def check_config_for_parameter(parameter_name):
    """
    Check config.ini and return value of parameter.
    :return: Value of desired parameter.
    """
    parameters_dict = parse_config("config.ini")
    try:
        return parameters_dict[parameter_name]
    except KeyError:
        return None
