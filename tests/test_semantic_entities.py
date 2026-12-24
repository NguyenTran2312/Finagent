import unittest

from src.semantic.entities import EntityRegistry

COMPANIES = {"VNM": "CTCP Sữa Việt Nam", "HPG": "CTCP Tập đoàn Hòa Phát"}


class EntityDefinitionTests(unittest.TestCase):
    def test_definition_is_sorted_and_includes_injected_aliases(self):
        definition = EntityRegistry(COMPANIES, aliases={"vinamilk": "VNM"}).definition()
        self.assertEqual(definition["companies"],
                         [["HPG", "CTCP Tập đoàn Hòa Phát"], ["VNM", "CTCP Sữa Việt Nam"]])
        self.assertIn(["vinamilk", ["VNM"]], definition["keys"])
        self.assertEqual(definition["keys"], sorted(definition["keys"], key=lambda k: k[0]))

    def test_definition_does_not_depend_on_insertion_order(self):
        reversed_companies = dict(reversed(list(COMPANIES.items())))
        self.assertEqual(EntityRegistry(COMPANIES).definition(),
                         EntityRegistry(reversed_companies).definition())


if __name__ == "__main__":
    unittest.main()
