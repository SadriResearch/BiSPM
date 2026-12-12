import unittest
import entry
class EntryChecks(unittest.TestCase):
 def test_absent_approval_rejected(self):
  with self.assertRaises(ValueError):entry.authorization({},'abc')
 def test_wrong_candidate_rejected(self):
  with self.assertRaises(ValueError):entry.authorization(dict(candidate_sha256='other',approved=True,scope='fitting_only_frozen_v05_both_modes',operator='test'),'abc')
 def test_generation_scope_rejected(self):
  with self.assertRaises(ValueError):entry.authorization(dict(candidate_sha256='abc',approved=True,scope='generation_and_validity_only',operator='test'),'abc')
 def test_exact_scope_accepted(self):
  entry.authorization(dict(candidate_sha256='abc',approved=True,scope='fitting_only_frozen_v05_both_modes',operator='test'),'abc')
 def test_fabricated_routing(self):
  calls=[];X={'fabricated':[]};y=[0];g=[0];c={};pred={'fake':[]}
  def ev(a,b,d,e):self.assertIs(a,X);calls.append('evaluate');return pred,[],{}
  def boot(a,b,d,e):self.assertIs(b,pred);calls.append('bootstrap');return {'fabricated':True}
  result=entry.fit_mode(X,y,g,c,ev,boot);self.assertEqual(calls,['evaluate','bootstrap']);self.assertTrue(result[3]['fabricated'])
if __name__=='__main__':unittest.main(verbosity=2)
