"""
Tests for the parameter bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_Parameter.py
"""

import inspect
import unittest

import librasr

CorpusDescription = librasr.CorpusDescription
InputNode = librasr.InputNode


def corpus_config(**params: str) -> librasr.Configuration:
    """A config selected to a CorpusDescription, with `params` set under its selection."""
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    for key, value in params.items():
        config.set(f"corpus.{key}", value)
    config.set_selection("lib-rasr.corpus")
    return config


class ParameterTest(unittest.TestCase):
    def test_every_exposed_parameter_is_readable(self):
        parameter_classes = (
            librasr.ParameterBool,
            librasr.ParameterChoice,
            librasr.ParameterInt,
            librasr.ParameterString,
            librasr.ParameterStringVector,
        )
        config = corpus_config()
        exposed = 0
        for class_name, cls in inspect.getmembers(librasr, inspect.isclass):
            for attribute in dir(cls):
                if not attribute.startswith("param_"):
                    continue
                parameter = getattr(cls, attribute)
                with self.subTest(parameter=f"{class_name}.{attribute}"):
                    self.assertIsInstance(parameter, parameter_classes)
                    self.assertTrue(parameter.name)
                    self.assertEqual(parameter(config), parameter.default_value)
                exposed += 1
        self.assertGreaterEqual(exposed, 31)

    def test_string(self):
        parameter = CorpusDescription.param_filename
        self.assertEqual(parameter.name, "file")
        self.assertTrue(parameter.short_description)  # the wording is RASR's to change
        self.assertEqual(parameter.default_value, "")
        self.assertEqual(parameter(corpus_config()), "")
        self.assertEqual(parameter(corpus_config(file="/data/corpus.xml.gz")), "/data/corpus.xml.gz")

    def test_bool(self):
        parameter = CorpusDescription.param_allow_empty_whitelist
        self.assertEqual(parameter.name, "allow-empty-whitelist")
        self.assertIs(parameter.default_value, False)
        self.assertIs(parameter(corpus_config()), False)
        for text, value in (("true", True), ("yes", True), ("1", True), ("false", False), ("off", False)):
            with self.subTest(text=text):
                self.assertIs(parameter(corpus_config(**{"allow-empty-whitelist": text})), value)
        with self.assertRaisesRegex(ValueError, 'invalid value "maybe" for parameter "allow-empty-whitelist"'):
            parameter(corpus_config(**{"allow-empty-whitelist": "maybe"}))

    def test_int(self):
        parameter = CorpusDescription.param_skip_first_segments
        self.assertEqual(parameter.name, "skip-first-segments")
        self.assertEqual(parameter.default_value, 0)
        self.assertEqual(parameter(corpus_config()), 0)
        self.assertEqual(parameter(corpus_config(**{"skip-first-segments": "12"})), 12)
        with self.assertRaises(ValueError):
            parameter(corpus_config(**{"skip-first-segments": "twelve"}))
        with self.assertRaises(ValueError):  # below the parameter's minimum of 0
            parameter(corpus_config(**{"skip-first-segments": "-1"}))

    def test_string_vector(self):
        parameter = CorpusDescription.param_segments_to_skip
        self.assertEqual(parameter.name, "segments-to-skip")
        self.assertEqual(parameter.default_value, [])
        self.assertEqual(parameter(corpus_config()), [])
        self.assertEqual(
            parameter(corpus_config(**{"segments-to-skip": "corpus/rec/seg1 corpus/rec/seg2"})),
            ["corpus/rec/seg1", "corpus/rec/seg2"],
        )

    def test_choice(self):
        parameter = InputNode.param_sample_type
        self.assertEqual(parameter.name, "sample-type")
        self.assertEqual(parameter.default_value, "u16")
        self.assertEqual(
            sorted(parameter.choice().identifiers()), sorted(InputNode.choice_sample_type.identifiers())
        )

        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        config.set_selection("lib-rasr.input")
        self.assertEqual(parameter(config), "u16")
        config.set("sample-type", "f32")
        self.assertEqual(parameter(config), "f32")
        config.set("sample-type", "f64")
        with self.assertRaisesRegex(ValueError, 'invalid value "f64" for parameter "sample-type"'):
            parameter(config)

    def test_choice_lookup_raises_for_unknown_keys(self):
        # Core::Choice::operator[] returns IllegalValue (-1) or an empty identifier on a miss
        choice = InputNode.choice_sample_type
        self.assertEqual(choice.identifier(choice.value("f32")), "f32")
        with self.assertRaisesRegex(ValueError, 'invalid identifier "f64"'):
            choice.value("f64")  # also rejected by param_sample_type, see test_choice
        with self.assertRaisesRegex(ValueError, "invalid value -1"):
            choice.identifier(-1)  # Choice::IllegalValue is never a valid value

    def test_value_is_read_relative_to_the_selection(self):
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        config.set("corpus.file", "/data/corpus.xml.gz")
        config.set("other.file", "/data/other.xml.gz")
        config.set_selection("lib-rasr.other")
        self.assertEqual(CorpusDescription.param_filename(config), "/data/other.xml.gz")
        config.set_selection("lib-rasr.corpus")
        self.assertEqual(CorpusDescription.param_filename(config), "/data/corpus.xml.gz")
        config.set_selection("lib-rasr.unset")
        self.assertEqual(CorpusDescription.param_filename(config), "")

    def test_wildcard_settings_apply(self):
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        config.set("*.skip-first-segments", "3")
        config.set_selection("lib-rasr.corpus")
        self.assertEqual(CorpusDescription.param_skip_first_segments(config), 3)


if __name__ == "__main__":
    unittest.main()
