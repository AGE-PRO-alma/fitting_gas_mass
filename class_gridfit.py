"""
wrapper class for AGEPRO thermochemical database. 
Used to interfase between the database and the (linear) interpolator that
is used in the MCMC fitting of e.g. disk mass, CO abundance,..

contact: leon.trapman@gmail.com 
"""
## note: this import list can probably be checked
import os,sys,shutil,copy
from string import Template
## import numerical/science modules
import numpy as np
from scipy.special import lambertw
from astropy import units as u
from astropy import constants as c
## import plotting modules
import matplotlib.pyplot as plt
from matplotlib import colors,cm,colorbar,patches

## the interpolator (https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html)
from scipy.interpolate import RegularGridInterpolator
## also consider (note: neither have been tested)
### Nearest nD (https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NearestNDInterpolator.html)
# from scipy.interpolate import NearestNDInterpolator
### Linear nD (https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.LinearNDInterpolator.html)
# from scipy.interpolate import LinearNDInterpolator


##### main class for the AGE-PRO grid
class DALI_modelgrid_interface():
    ## list of model keys
    _keylist = ['mass','Rc','gd','star','VS','DS','CR','xCO']
    ## maximum ranges of all parameters
    _minmax  = {'mass':  [1e-6,0.5],    # [Msun]
                'Rc'   : [1,300],       # [au]
                'gd'   : [10,1000],     # [-]
                'star' : [0.1,17.0],     # [Lsun]
                'VS'   : [0.1,0.25],    # -> psi [-]
                'DS'   : [0.8,0.9],    # -> flarge [-]
                'CR'   : [1e-20,1e-16], # [s^-1]
                'xCO'  : [3e-7,1e-4]    # [-]
                }
    ## translation dictionary
    _translate_full ={'mass': {'_ky':'mdisk_txt',
                            'dbkeys':['Mdisk_1Em6','Mdisk_1Em5','Mdisk_1Em4',
                                      'Mdisk_1Em3','Mdisk_1Em2','Mdisk_1Em1',
                                      'Mdisk_5Em1'],
                              'keys':['m6','m5','m4','m3','m2','m1','m51'],
                              'vals':[1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5]},
                      'Rc':   {'_ky': 'Rc_txt',
                            'dbkeys': ['Rc_1AU','Rc_5AU','Rc_15AU','Rc_30AU','Rc_60AU',
                                       'Rc_120AU','Rc_180AU','Rc_300AU'],
                              'keys':['r1','r5','r15','r30','r60','r120','r180','r300'],
                              'vals':[1.,5., 15.,30.,60.,120.,180.,300.]},
                      'gd':   {'_ky':'gdrat_txt',
                            'dbkeys':['gd10','gd100','gd1000'],
                              'keys':['gd1','gd2','gd3'],
                              'vals':[10.,100.,1000.]},
                      'star': {'_ky':'stellar_prop',
                            'dbkeys':['pale','faint','intermediate','bright',
                                      'solar','herbig'],
                              'keys':['s0','s1','s2','s3','s6','s7'],
                              'vals':[0.1,0.25,0.5,1.0,3.0,17.0]},
                      'VS':   {'_ky':'vert_struct',
                            'dbkeys':['flat','flared'],
                              'keys':['vs1','vs2'],
                              'vals': [0.1,0.25]},       ## this could also be 0,1 
                     'DS':    {'_ky': 'dust_prop',
                            'dbkeys':['young','evolved'],
                              'keys':['d1','d2'],
                              'vals': [0.8,0.9]},
                     'xCO':   {'_ky':'',             ## this is not a key itself, but part of the line flux keys
                               'keys':['CO3Em7','CO1Em6','CO3Em6','CO1Em5','CO3Em5',''],
                               'vals':[3e-7,1e-6,3e-6,1e-5,3e-5,1e-4]},
                     'CR':    {'_ky':'',
                               'keys': ['CR1Em20','CR1Em19','CR1Em18','CR1Em17','CR1Em16'],
                               'vals': [1e-20,1e-19,1e-18,1e-17,1e-16]}
                    }
    _translate_empty = {'mass': {'_ky':'mdisk_txt','keys':[],'dbkeys':[],'vals':[]},
                        'Rc':   {'_ky': 'Rc_txt','keys':[],'dbkeys':[],'vals':[]},
                        'gd':   {'_ky':'gdrat_txt','keys':[],'dbkeys':[],'vals':[]},
                        'star': {'_ky':'stellar_prop','keys':[],'dbkeys':[],'vals':[]},
                        'VS':   {'_ky': 'vert_struct','keys':[],'dbkeys':[],'vals':[]}, 
                        'DS':    {'_ky': 'dust_prop','keys':[],'dbkeys':[],'vals':[]},
                        'xCO':   {'_ky':'','keys':[],'vals':[]}, 
                        'CR':    {'_ky':'','keys':[],'vals':[]}}
    ## info for auto selecting lines
    prefix = 'F'
    flux_identifier = 'Jy'
    incl_identifier = 'incl'
    delimiter = '_'
    carbon_lines = ['CO','12CO','13CO','C18O','C17O',
                    '13C18O','13C17O','CI','CII','HN2+','N2H+','HN2p','N2Hp']
    cosmic_ray_lines = ['HN2+','N2H+','HN2p','N2Hp']
    ## default cosmic ray ionization rate value if other this parameter is not varied
    CRrate_default = 'CR1Em17'
    ## default inclination if only one inclination is present/not defined
    incl_default = 0.
    ## sizes(=keys that start with 'R') that are not observed sizes
    _excluded_sizes = ['Rc','Rout','Rc_txt','Rcav','Rgap']
    
    ### flag for missing inclinded 2 micron point in AGEPRO grid
    flag_2micron_incl = True
    
    def __init__(self,database,grid='core',
                 rng_mdisk = None,rng_Rc = None,rng_gd = None,
                 rng_star = None,rng_vs = None,rng_ds = None,
                 rng_cr = None,rng_xCO = None,rng_Rcav=None,
                 _limit_cr = True,
                 inclinations = None,
                 line_selection_dict=None,
                 verbose=False,longform=False):
        ## initialize the database
        self.database = database
        
        ## change parameters based which grid this is
        assert grid in ['core','young','cavity'],'grid must be "core","young", or "cavity"'
        self._gridtype = grid
        if grid=='young':
            _limit_cr=False
            self._update_for_young_disks()
        elif grid=='cavity':
            self._update_for_cavity_disks()
        
        ## make local copy keys (important later)
        self._keys = copy.deepcopy(self._keylist)
        ## set how much is printed to screen
        self.verbose = verbose
        self.longform = longform    ## used in the _make_flux_array function 
        
        ## set requested ranges
        self.rng_mdisk = rng_mdisk
        self.rng_Rc    = rng_Rc
        self.rng_gd    = rng_gd
        self.rng_star  = rng_star
        self.rng_vs    = rng_vs
        self.rng_ds    = rng_ds
        self.rng_cr    = rng_cr
        self.rng_xCO   = rng_xCO
        if grid=='cavity':
            self.rng_Rcav = rng_Rcav
            if rng_Rcav is None: self.rng_Rcav  = self._minmax['Rcav']
        if rng_mdisk is None: self.rng_mdisk = self._minmax['mass']
        if rng_Rc is None: self.rng_Rc = self._minmax['Rc']
        if rng_gd is None: self.rng_gd = self._minmax['gd']
        if rng_star is None: self.rng_star = self._minmax['star']
        if rng_vs is None: self.rng_vs = self._minmax['VS']
        if rng_ds is None: self.rng_ds = self._minmax['DS']
        if rng_xCO is None: self.rng_xCO = self._minmax['xCO']
        if rng_cr is None: 
            if _limit_cr:
                self.rng_cr = [1e-19,1e-17]
            else:
                self.rng_cr = self._minmax['CR']
                
        ## check for multiple inclinations
        if inclinations is None:
            self._identify_inclinations_in_db()
        else:
            self.inclinations = inclinations
            self._test_inclinations()

        ## fill _translate dictionary
        self._fill_translate()
        
        ## determine fluxes in database
        if line_selection_dict is None:
            self._identify_lines_in_db()
        else:
            self.line_dict = line_selection_dict
        self._test_line_dict()
        
        ## determine what subset of fluxes also have sizes
        self._identify_sizes_in_db()
        
        ## build a generalized line and size templates
        self._build_line_template()
        self._build_size_template()
        
        ## initialize the flux arrays
        self._flux_arrays = {}
        
        ## initialize the size arrays
        self._size_arrays = {}
        
        ## initialize the interpolators
        self._interpolators = {}
        
        ## check if all inclinations are present for all lines
        if self._is_inclined:
            self._crosscheck_lines_and_inclinations()
            if len(self.inclinations)==1:
                del self._keys[self._keys.index('incl')]
            print(self._keys)
        
    ############################################################
    ## integrity checkers
    def _test_inclinations(self):
        if isinstance(self.inclinations,float) or isinstance(self.inclinations,int):
            self.inclinations = [self.inclinations]
        assert len(self.inclinations) > 0, 'must have at least one inclination'
        if len(self.inclinations)==1:
            self.incl_default = self.inclinations[0]
    
        self._is_inclined = True
        
    def _test_line_dict(self):
        assert len(self.line_dict.keys()) > 0,'line dict must have at least one species!'
        for mol in self.line_dict.keys():
            transitions = self.line_dict[mol]
            assert isinstance(transitions,list) or isinstance(transitions,tuple),'linelist of {} is not a list or tuple'.format(mol)
            assert len(self.line_dict[mol]) >0, '{} has zero lines'.format(mol)
            
    def _check_transitions(self,transitions):
        assert isinstance(transitions,list),'transitions must be a list of the form [[mol1,line1],[mol2,line2],..]'
        ## check shape
        for entry in transitions:
            assert len(entry)==2,'problem with {}: each entry must consist of [mol,line]'.format(entry)
        ## check against database
        for mol,line in transitions:
            assert mol in self.line_dict.keys(),'requested mol {} not in database'.format(mol)
            assert line in self.line_dict[mol], 'line {} not available for {} (in database)'.format(line,mol)
        ## check if the reconstructed key is in database
        checked_keys = []
        for mol,line in transitions:
            line_key_dict = {'mol':mol,'line':line,'crrate':'','coabu':''}
            if self._is_inclined:
                line_key_dict['incl'] = self.inclinations[0]
            if mol in self.cosmic_ray_lines:
                line_key_dict['crrate'] = self.delimiter+self.CRrate_default
            if 'xCO' in self._keys and mol in self.carbon_lines: ## this one is a bit more involved
                for ky in self._translate['xCO']['keys']:
                    if ky != '': ## take the first "non-zero" one
                        line_key_dict['coabu'] = self.delimiter+ky
                        break
            line_key = self._line_template.substitute(line_key_dict)
            if  line_key not in self.database.keys():
                print('line key obtained from [{},{}] not in database [key={}]'.format(mol,line,line_key))
                checked_keys.append(False)
            checked_keys.append(True)
        assert all(checked_keys), 'one or more generated keys for the provided transitions are not in the database'
    
    def _check_sizes(self,sizes_info):
        assert isinstance(sizes_info,list),'sizes must be a list of the form [[mol1,line1,frac1,beam1],[mol2,line2,frac2,beam2],..]'
        ## check shape
        for entry in sizes_info:
            assert len(entry)==4,'problem with {}: each entry must consist of [mol,line,frac,beam]'.format(entry)
        ## check against database
        for mol,line,frac,beam in sizes_info:
            if not isinstance(beam,float) or beam==0.0 or beam==0:
                beam='native'
            else:
                beam = '{:.2f}beam'.format(beam)
            Rfrac = 'R{:.0f}'.format(frac*100)
            assert mol in self.size_dict.keys(),'requested mol {} not in database'.format(mol)
            assert line in self.size_dict[mol], 'line {} not available for {} (in database)'.format(line,mol)
            assert Rfrac in self.size_dict[mol][line], '{} not available for {} {}'.format(Rfrac,mol,line)
            assert beam in self.size_dict[mol][line][Rfrac], '{} not measured for a {} for {} {}'.format(Rfrac,beam,mol,line)
            
        ## check if the reconstructed key is in database
        checked_keys = []
        for mol,line,frac,beam in sizes_info:
            if not isinstance(beam,float) or beam==0.0 or beam==0:
                beam='native'
            else:
                beam = '{:.2f}beam'.format(beam)
            frac = '{:.0f}'.format(frac*100)
            size_info_dict = {'mol':mol,'line':line,'frac':frac,'beam':beam,
                              'crrate':'','coabu':''}
            if self._is_inclined:
                size_info_dict['incl'] = self.inclinations[0]
            if mol in self.cosmic_ray_lines:
                size_info_dict['crrate'] = self.delimiter+self.CRrate_default
            if 'xCO' in self._keys and mol in self.carbon_lines: ## this one is a bit more involved
                for ky in self._translate['xCO']['keys']:
                    if ky != '': ## take the first "non-zero" one
                        size_info_dict['coabu'] = self.delimiter+ky
                        break
            if mol.upper()=='CONT':
                size_key = self._size_cont_template.substitute(size_info_dict)
            else:
                size_key = self._size_mol_template.substitute(size_info_dict)
            if  size_key not in self.database.keys():
                print('size key obtained from [{},{},{},{}] not in database [key={}]'.format(mol,line,frac,beam,size_key))
                checked_keys.append(False)
            checked_keys.append(True)
        assert all(checked_keys), 'one or more generated keys for the provided transitions are not in the database'
            
    def _crosscheck_with_flux_arrays(self,transitions):
        crosscheck = [False]*len(transitions)
        for i,(mol,line) in enumerate(transitions):
            tr_key = self._transition_key(mol,line)
            if tr_key in self._flux_arrays.keys():
                crosscheck[i] = True
            else:
                print('no flux array for {} --> cannot make an interpolator'.format([mol,line]))
        assert all(crosscheck), 'cannot make an interpolator for one or more of transitions'
            
    def _crosscheck_lines_and_inclinations(self):
        all_oke = True
        oke_lines,all_lines = [],[]
        for mol,transitions in self.line_dict.items():
            for line in transitions:
                part_oke = True
                for incl in self.inclinations:
                    line_key_dict = {'coabu':'','crrate':'',
                                     'mol':mol,'line':line,
                                     'incl':incl}
                    if mol in self.cosmic_ray_lines:
                        line_key_dict['crrate'] = self.delimiter+self.CRrate_default
                    line_key = self._line_template.substitute(line_key_dict)
                    if line_key not in self.database.keys():
                        part_oke=False
                        all_oke = False
                    
                    if self.flag_2micron_incl and 'cont_2.0' in line_key:
                        part_oke=True
                        all_oke = True
                if part_oke:
                    oke_lines.append(self._transition_key(mol,line))
                all_lines.append(self._transition_key(mol,line))
        if not all_oke:
            print('requested inclinations ({}) available for:'.format(self.inclinations))
            for line in oke_lines:
                print(' ',line)
            print('inclinations ({}) not available for:'.format(self.inclinations))
            for line in set(all_lines).difference(set(oke_lines)):
                print(' ',line)
            print('running the code for these molecules/transitions will result in errors')

    def _check_key(self,mkey):
        outp = mkey.split('.')[:-1]
        if len(outp)==6: ## for core/young grids
            mass,size,gd,star,vs,ds = outp
            cav_ok = True
        else:
            cav,mass,size,gd,star,vs,ds = outp
            cav_ok = cav in self._translate['Rcav']['keys']
        m_ok  = mass in self._translate['mass']['keys']
        r_ok  = size in self._translate['Rc']['keys']
        g_ok  = gd in self._translate['gd']['keys']
        S_ok  = star in self._translate['star']['keys']
        vs_ok = vs in self._translate['VS']['keys']
        ds_ok = ds in self._translate['DS']['keys']
        return all([cav_ok,m_ok,r_ok,g_ok,S_ok,vs_ok,ds_ok]) 
   
    ############################################################
    ## interpretors
    def _identify_inclinations_in_db(self):
        ## select all keys that include the identifier
        preselection = [key for key in self.database.keys() if self.flux_identifier in key]
        assert len(preselection) > 0, 'no keys found in database that include [{}] --> cannot auto select lines'.format(flux_identifier)
        
        if not any([self.incl_identifier in key for key in preselection]): ## no inclination is provided, assume default (face-one)
            self._is_inclined = False
            return [self.incl_default]
        
        self_is_inclined = True ## note: this includes a specified inclination of 0 (just for consistency
        incl_candidates = []
        for key in preselection: ## this can potentially be done faster/nicer
            for elem in key.split(self.delimiter): 
                if self.incl_identifier in elem:
                    incl_candidates.append(elem)
                    break
                    
        ## convert inclination text snippets into numbers
        inclinations = []
        import re
        for incltxt in set(incl_candidates):
            identifier,incl,_ = re.split('(\d+)',incltxt) ## splits text into numbers and text
            
            inclinations.append(float(incl))
            ## check identifier
            if identifier != self.incl_identifier:
                print('found new inclination identifier [{} vs {}]'.format(identifier,self.incl_identifier))
                print('  --> will use {} instead'.format(identifier))
                self.incl_identifier = identifier
                
        ## check if there is a default inclination
        if len(inclinations)==1:
            print('setting new default inclination: {}'.format(inclinations[0]))
            self.incl_default = inclinations[0]
            
        ## attach inclinations to class
        self.inclinations = inclinations
        self._is_inclined=True
        
    def _identify_lines_in_db(self):
        ## select all keys that include the identifier
        preselection = [key for key in self.database.keys() if self.flux_identifier in key]
        assert len(preselection) > 0, 'no keys found in database that include [{}] --> cannot auto select lines'.format(flux_identifier)

        ## assume formatting is *+delimiter+mol+delimiter+line+flux+flux_identifier
        selection = {}

        for key in preselection:
            if not key.startswith(self.prefix): continue ## mainly filters out SEDs
            
            if self._is_inclined:
                mol,line = key.split(self.delimiter)[-4:-2]
            else:
                mol,line = key.split(self.delimiter)[-3:-1]
                
            if mol in selection.keys():
                if line in selection[mol]: 
                    continue
                else:
                    selection[mol] += [line]
            else:
                selection[mol] = [line]
        self.line_dict = selection
        
    def _identify_sizes_in_db(self):
        ## sizes is a subset of lines
        self.size_dict = {}
        for mol in self.line_dict.keys():
            self.size_dict[mol] = {}
            for line in self.line_dict[mol]:
                self.size_dict[mol][line] = {}
        ## select all keys that start with R
        preselection = [key for key in self.database.keys() if (key.startswith('R') and key not in self._excluded_sizes)]
        if len(preselection) == 0:
            ## not a hard requirement
            print('WARNING: no keys found in database that start with R --> cannot auto select sizes')
            return
        ## go through the preselected keys and parse them
        for key in preselection:
            Rfrac,beam = key.split(self.delimiter)[:2]
            if self._is_inclined:
                mol,line = key.split(self.delimiter)[-3:-1]
            else:
                mol,line = key.split(self.delimiter)[-2:]
            ## restructure continuum
            if line.endswith('um'):
                line = '{:.1f}'.format(float(line[:-2]))
            
            if Rfrac not in self.size_dict[mol][line].keys():
                self.size_dict[mol][line][Rfrac] = [beam]
                
            elif beam not in self.size_dict[mol][line][Rfrac]:
                self.size_dict[mol][line][Rfrac].append(beam)
        
    def _transition_key(self,mol,line):
        return mol+self.delimiter+line
        
    def _size_key(self,mol,line,frac,beam):
        if not isinstance(beam,float) or beam==0.0 or beam==0:
            beam='native'
        else:
            beam = '{:.2f}beam'.format(beam)
        R = 'R{:.0f}'.format(frac*100)
        dlm = self.delimiter
        return R+dlm+mol+dlm+line+dlm+beam
        
        return mol+self.delimiter+line
        
    def _key_to_id(self,mkey):
        outp = mkey.split('.')[:-1]
        if len(outp)==6:
            mass,size,gd,star,vs,ds = outp
        else:
            cav,mass,size,gd,star,vs,ds = outp
            ic = self._translate['Rcav']['keys'].index(cav)
        im = self._translate['mass']['keys'].index(mass)
        ir = self._translate['Rc']['keys'].index(size)
        ig = self._translate['gd']['keys'].index(gd)
        iS = self._translate['star']['keys'].index(star)
        ivs= self._translate['VS']['keys'].index(vs)
        ids= self._translate['DS']['keys'].index(ds)

        if len(outp)==6:
            return 0,im,ir,ig,iS,ivs,ids
        else:
            return ic,im,ir,ig,iS,ivs,ids
        
    ############################################################
    ## constructors
    def _fill_translate(self):
        ## start with empty dict
        self._translate  = copy.deepcopy(self._translate_empty)
        ## collect parameter ranges
        range_dict = {'mass':self.rng_mdisk,'Rc':self.rng_Rc,'gd':self.rng_gd,
                      'star':self.rng_star,'VS':self.rng_vs,'DS':self.rng_ds,
                      'xCO':self.rng_xCO,'CR':self.rng_cr}
        if self._gridtype=='cavity':
            range_dict['Rcav'] = self.rng_Rcav
                      
        ## fill translate dict
        for param in self._keys:
            for ik,(key,val) in enumerate(zip(self._translate_full[param]['keys'],self._translate_full[param]['vals'])):
                if _in_range(val,range_dict[param]):
                    self._translate[param]['keys'].append(key)
                    self._translate[param]['vals'].append(val)
                    if param not in ['xCO','CR']:
                        dbkey = self._translate_full[param]['dbkeys'][ik]
                        self._translate[param]['dbkeys'].append(dbkey)
        ## if necessary, add inclinations
        if self._is_inclined:
            self._translate['incl'] = {}
            self._translate['incl']['keys'] = ['']*len(self.inclinations)
            self._translate['incl']['vals'] = self.inclinations
            self._keys += ['incl']
        
                        
        ## filter all single entry keys (which cannot be fit)
        _any_empty = False
        self.mask = None
        
        to_be_removed = []
        for param in self._keys:
            if len(self._translate[param]['vals']) ==1 and param not in ['incl','xCO','CR']:
                _ky = self._translate[param]['_ky']
                _val = self._translate[param]['dbkeys'][0]
                print(_ky,_val)
                print('filtering {} for only {}'.format(param,self._translate[param]['vals'][0]))
                if self.mask is None:
                    self.mask = self.database[_ky]==_val
                else:
                    self.mask = np.logical_or(self.mask,self.database[_ky]==_val)
                to_be_removed.append(param)
            ## sanity check: not empty entries
            elif len(self._translate[param]['vals']) < 1:
                print('range for parameter {} is empty!'.format(param))
                _any_empty = True
        assert not _any_empty, 'one or more parameter are outside the grid!!'
        for param in to_be_removed:
            del range_dict[param]
            del self._keys[self._keys.index(param)]
        
        ## save range dict
        self.range_dict = range_dict
 
    def _build_line_template(self):
        template_string = self.prefix
        template_string +='${coabu}'
        template_string +='${crrate}'
        template_string +=self.delimiter
        template_string +='${mol}'
        template_string +=self.delimiter
        template_string +='${line}'
        template_string +=self.delimiter
        if self._is_inclined:
            template_string +=self.incl_identifier
            template_string +='${incl}'
            template_string += self.delimiter
        template_string +=self.flux_identifier
        self._line_template = Template(template_string)
        
    def _build_size_template(self):
        template_string = 'R'
        template_string +='${frac}'
        template_string +=self.delimiter
        template_string +='${beam}'
        template_string +='${coabu}'
        template_string +='${crrate}'
        template_string +=self.delimiter
        template_string +='${mol}'
        template_string +=self.delimiter
        template_string +='${line}'
        if self._is_inclined:
            template_string +=self.delimiter
            template_string +=self.incl_identifier
            template_string +='${incl}'
        self._size_mol_template = Template(template_string)

        template_string = 'R'
        template_string +='${frac}'
        template_string +=self.delimiter
        template_string +='${beam}'
        template_string +='_cont'
        template_string +=self.delimiter
        template_string +='${wave}'
        if self._is_inclined:
            template_string +=self.delimiter
            template_string +=self.incl_identifier
            template_string +='${incl}'
        self._size_cont_template = Template(template_string)
        
    def make_flux_arrays(self,transitions,update=False):
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        _filtered_transitions = []
        for tr in transitions:
            if isinstance(tr[1],str) and len(tr[1])==2:
                tr = [tr[0],tr[1][0]]
            elif tr[0]=='cont':
                tr = [tr[0],'{:.1f}'.format(float(tr[1]))]
            _filtered_transitions.append(tr)
        transitions = _filtered_transitions
    
        self._check_transitions(transitions)
        ## remove entries from transitions that have already been done
        if not update:
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._flux_arrays.keys():
                    print('array for {} already present, skipping it'.format(transitions[i]))
                    del transitions[i]
        if len(transitions)==0: ## all transitions are already there
            return
        print('checked transitions')
        
        if self.mask is None:
            DBf = self.database
        else:
            DBf = self.database[self.mask]
        
        ## determine the size of the array
        Nmass = len(self._translate['mass']['keys'])
        Nsize = len(self._translate['Rc']['keys'])
        Ngd   = len(self._translate['gd']['keys'])
        Nstar = len(self._translate['star']['keys'])
        Nvs   = len(self._translate['VS']['keys'])
        Nds   = len(self._translate['DS']['keys'])
        if self._gridtype=='cavity':
            Ncav = len(self._translate['Rcav']['keys'])
        else:
            Ncav = 1
        
        Ncr  = len(self._translate['CR']['vals'])
        Nxco = len(self._translate['xCO']['vals'])
        if self._is_inclined and len(self.inclinations) >1:
            Nincl= len(self._translate['incl']['vals'])
        else:
            Nincl = 1
         
        ### make empty flux arrays
        array_list = []
        
        ## convert transitions to line keys
        self._build_line_template()
        list_of_line_keys = []
        number_fluxes_per_transition = []
        flags = []
        for transition in transitions:
            array_list.append(np.full((Ncav,Nmass,Nsize,Ngd,Nstar,Nvs,Nds,Ncr,Nxco,Nincl),np.nan))
            mol,line = transition
            line_info = {'mol':mol,
                         'line':line}
            Ntr = 0
            for inclkey in self._translate['incl']['vals']: ## note: non-inclined / single inclined models need this entry too
                line_info['incl'] = inclkey

                if mol not in self.carbon_lines and mol not in self.cosmic_ray_lines:
                    ## CR and XCO don't affect this line, fill array with single value
                    line_info['coabu']=''
                    line_info['crrate']=''
                    line_key = self._line_template.substitute(line_info)
                    list_of_line_keys.append(line_key)
                    flags.append('_')
                    Ntr+=1
                elif mol not in self.carbon_lines:
                    ## line is only affected by CR
                    line_info['coabu']=''
                    for crrate in self._translate['CR']['keys']:
                        line_info['crrate'] = self.delimiter + crrate
                        line_key = self._line_template.substitute(line_info)
                        list_of_line_keys.append(line_key)
                        flags.append('cr-only')
                        Ntr+=1
                elif mol not in self.cosmic_ray_lines:
                    ## line is only affected by xCO
                    line_info['crrate']=''
                    for xCO in self._translate['xCO']['keys']:
                        if xCO !='':
                            line_info['coabu']= self.delimiter + xCO
                        else:
                            line_info['coabu']= ''   
                        line_key = self._line_template.substitute(line_info)
                        list_of_line_keys.append(line_key)
                        flags.append('xco-only')
                        Ntr+=1
                else:
                    ## line is affected by both CR and xCO
                    for crrate in self._translate['CR']['keys']:
                        for xCO in self._translate['xCO']['keys']:
                            line_info['crrate'] = self.delimiter + crrate
                            if xCO !='':
                                line_info['coabu']= self.delimiter + xCO
                            else:
                                line_info['coabu']= ''
                            line_key = self._line_template.substitute(line_info)
                            list_of_line_keys.append(line_key)
                            flags.append('xco+cr')
                            Ntr+=1
            number_fluxes_per_transition.append(Ntr)
        print('collected keys')
            
        ### turning data base into flux arrays
        for entry in DBf[['model_txt_ID']+list_of_line_keys].to_numpy():
            mkey,all_fluxes = entry[0],entry[1:]
            if not self._check_key(mkey):
                continue
            model_id = self._key_to_id(mkey)
            start = 0
            for i,(arr,Ntr) in enumerate(zip(array_list,number_fluxes_per_transition)):
                fluxes_tr = np.array(all_fluxes[start:start+Ntr])
                flag = flags[start:start+Ntr][0]
                
                if flag=='_': ## only inclination, reshape to Ncr x Nxco
                    array_list[i][model_id] = fluxes_tr[None,None,:]*np.ones((Ncr,Nxco,Nincl))
                elif flag=='cr-only':
                    array_list[i][model_id] = np.rollaxis(np.rollaxis(fluxes_tr.reshape(Nincl,Ncr)[:,None],1),2)*np.ones((Ncr,Nxco,Nincl))
                elif flag=='xco-only':
                    array_list[i][model_id] = np.rollaxis(fluxes_tr.reshape(Nincl,Nxco),1)[None,:]*np.ones((Ncr,Nxco,Nincl))
                else:
                    array_list[i][model_id] = np.rollaxis(np.rollaxis(fluxes_tr.reshape(Nincl,Ncr,Nxco),2),2)
          
                start+=Ntr
                
                
        print('made array')
        for transition,arr in zip(transitions,array_list):
            mol,line = transition
            if self._gridtype=='cavity':
                self._flux_arrays[self._transition_key(mol,line)] = arr
            else: ## strip of the cavity axis
                self._flux_arrays[self._transition_key(mol,line)] = arr[0]
        print('done!')
    
    def make_size_arrays(self,sizes_info,update=False,fill_value=0.0):
        ## shape of a single entry: [mol,line,frac,beam]
        
        ## check if only a single transition
        if len(sizes_info)==4 and isinstance(sizes_info[0],str):
            sizes_info = [sizes_info]
        _filtered_sizes_info = []
        for tr in sizes_info:
            if isinstance(tr[1],str) and len(tr[1])==2:
                tr = [tr[0],tr[1][0],tr[2],tr[3]]
            elif tr[0]=='cont':
                tr = [tr[0],'{:.1f}'.format(float(tr[1])),tr[2],tr[3]]
            _filtered_sizes_info.append(tr)
        sizes_info = _filtered_sizes_info
    
        self._check_sizes(sizes_info)
        ## remove entries from transitions that have already been done
        if not update:
            for i,(mol,line,frac,beam) in enumerate(sizes_info):
                if self._size_key(mol,line,frac,beam) in self._size_arrays.keys():
                    print('array for {} already present, skipping it'.format(sizes_info[i]))
                    del sizes_info[i]
        if len(sizes_info)==0: ## all transitions are already there
            return
        print('checked transitions')
        
        if self.mask is None:
            DBf = self.database
        else:
            DBf = self.database[self.mask]
        
        ## determine the size of the array
        Nmass = len(self._translate['mass']['keys'])
        Nsize = len(self._translate['Rc']['keys'])
        Ngd   = len(self._translate['gd']['keys'])
        Nstar = len(self._translate['star']['keys'])
        Nvs   = len(self._translate['VS']['keys'])
        Nds   = len(self._translate['DS']['keys'])
        if self._gridtype=='cavity':
            Ncav = len(self._translate['Rcav']['keys'])
        else:
            Ncav = 1
        
        Ncr  = len(self._translate['CR']['vals'])
        Nxco = len(self._translate['xCO']['vals'])
        if self._is_inclined and len(self.inclinations) >1:
            Nincl= len(self._translate['incl']['vals'])
        else:
            Nincl = 1
         
        ### make empty flux arrays
        array_list = []
        
        ## convert transitions to line keys
        self._build_size_template()
        list_of_size_keys = [] 
        number_sizes_per_transition = [] 
        flags = []
        for entry in sizes_info: 
            array_list.append(np.full((Ncav,Nmass,Nsize,Ngd,Nstar,Nvs,Nds,Ncr,Nxco,Nincl),np.nan))
            mol,line,frac,beam = entry
            size_info = {'mol':mol,
                         'line':line,
                         'frac':frac,
                         'beam':beam}
            if not isinstance(beam,float) or beam==0.0 or beam==0:
                size_info['beam']='native'
            else:
                size_info['beam'] = '{:.2f}beam'.format(beam)
            size_info['frac'] = '{:.0f}'.format(frac*100)
            Ntr = 0
            for inclkey in self._translate['incl']['vals']: ## note: non-inclined / single inclined models need this entry too
                size_info['incl'] = inclkey

                if mol not in self.carbon_lines and mol not in self.cosmic_ray_lines:
                    ## CR and XCO don't affect this line, fill array with single value
                    size_info['coabu']=''
                    size_info['crrate']=''
                    if mol.upper()=='CONT':
                        size_key = self._size_cont_template.substitute(size_info)
                    else:
                        size_key = self._size_mol_template.substitute(size_info)
                        
                    list_of_size_keys.append(size_key)
                    flags.append('_')
                    Ntr+=1
                elif mol not in self.carbon_lines:
                    ## line is only affected by CR
                    size_info['coabu']=''
                    for crrate in self._translate['CR']['keys']:
                        size_info['crrate'] = self.delimiter + crrate
                        size_key = self._size_mol_template.substitute(size_info)
                        ## NOTE: continuum is never in carbon_lines or CR_lines
                        list_of_size_keys.append(size_key)
                        flags.append('cr-only')
                        Ntr+=1
                elif mol not in self.cosmic_ray_lines:
                    ## line is only affected by xCO
                    size_info['crrate']=''
                    for xCO in self._translate['xCO']['keys']:
                        if xCO !='':
                            size_info['coabu']= self.delimiter + xCO
                        else:
                            size_info['coabu']= ''   
                        size_key = self._size_mol_template.substitute(size_info)
                        ## NOTE: continuum is never in carbon_lines or CR_lines
                        list_of_size_keys.append(size_key)
                        flags.append('xco-only')
                        Ntr+=1
                else:
                    ## line is affected by both CR and xCO
                    for crrate in self._translate['CR']['keys']:
                        for xCO in self._translate['xCO']['keys']:
                            size_info['crrate'] = self.delimiter + crrate
                            if xCO !='':
                                size_info['coabu']= self.delimiter + xCO
                            else:
                                size_info['coabu']= ''
                            size_key = self._size_mol_template.substitute(size_info)
                            ## NOTE: continuum is never in carbon_lines or CR_lines
                            list_of_size_keys.append(size_key)
                            flags.append('xco+cr')
                            Ntr+=1
            number_sizes_per_transition.append(Ntr)
        print('collected keys')
            
        ### turning data base into flux arrays
        for entry in DBf[['model_txt_ID']+list_of_size_keys].to_numpy():
            mkey,all_sizes = entry[0],entry[1:]
            if not self._check_key(mkey):
                continue
            model_id = self._key_to_id(mkey)
            start = 0
            for i,(arr,Ntr) in enumerate(zip(array_list,number_sizes_per_transition)):
                sizes_tr = np.array(all_sizes[start:start+Ntr])
                flag = flags[start:start+Ntr][0]
                
                if flag=='_': ## only inclination, reshape to Ncr x Nxco
                    array_list[i][model_id] = sizes_tr[None,None,:]*np.ones((Ncr,Nxco,Nincl))
                elif flag=='cr-only':
                    array_list[i][model_id] = np.rollaxis(np.rollaxis(sizes_tr.reshape(Nincl,Ncr)[:,None],1),2)*np.ones((Ncr,Nxco,Nincl))
                elif flag=='xco-only':
                    array_list[i][model_id] = np.rollaxis(sizes_tr.reshape(Nincl,Nxco),1)[None,:]*np.ones((Ncr,Nxco,Nincl))
                else:
                    array_list[i][model_id] = np.rollaxis(np.rollaxis(sizes_tr.reshape(Nincl,Ncr,Nxco),2),2)
          
                start+=Ntr
                
                
        print('made array')
        print(' * setting all missing sizes to {}'.format(fill_value))
        for entry,arr in zip(sizes_info,array_list):
            arr_filtered = np.nan_to_num(arr,nan=fill_value)
            if self._gridtype=='cavity':
                self._size_arrays[self._size_key(*entry)] = arr_filtered
            else: ## strip off the cavity axis
                self._size_arrays[self._size_key(*entry)] = arr_filtered[0]
            
        print('done!')
        
    def make_interpolators(self,transitions,sizes=[],update=False,kwargs = {'method':'linear','bounds_error':False,'fill_value':None}):
        #### process provided transitions
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        _filtered_transitions = []
        for tr in transitions:
            if isinstance(tr[1],str) and len(tr[1])==2:
                tr = [tr[0],tr[1][0]]
            elif tr[0]=='cont':
                tr = [tr[0],'{:.1f}'.format(float(tr[1]))]
            _filtered_transitions.append(tr)
        transitions = _filtered_transitions
        self._check_transitions(transitions)
        self._crosscheck_with_flux_arrays(transitions)
        
        #### if present: process provided sizes
        if len(sizes) > 0:
            ## check if only a single transition
            if len(sizes)==4 and isinstance(sizes[0],str):
                sizes = [sizes]
            _filtered_sizes = []
            for tr in sizes:
                if isinstance(tr[1],str) and len(tr[1])==2:
                    tr = [tr[0],tr[1][0],tr[2],tr[3]]
                elif tr[0]=='cont':
                    tr = [tr[0],'{:.1f}'.format(float(tr[1])),tr[2],tr[3]]
                _filtered_sizes.append(tr)
            sizes = _filtered_sizes
            self._check_sizes(sizes)
        print(sizes)
        
        ## filter out the keys that have only a single value
        keys = copy.deepcopy(self._keys)
        
        ## make the parameter ranges for the interpolators 
        ranges = []
        for ky in keys:
            if ky in ['xCO','CR']:
                if len(self._translate[ky]['vals'])==1: continue
            
            if ky in ['mass','xCO','CR','gd']:
                ranges.append(np.log10(self._translate[ky]['vals']))
            else:
                ranges.append(self._translate[ky]['vals'])
        ranges = tuple(ranges)
        
        if not update:
            ## remove entries from transitions that have already been done
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._interpolators.keys():
                    del transitions[i]
            ## remove entries from sizes that have already been done
            for i,(mol,line,frac,beam) in enumerate(sizes):
                if self._size_key(mol,line,frac,beam) in self._interpolators.keys():
                    del sizes[i]
        
        ## everything is already there
        if len(transitions)==0 and len(sizes)==0:
            return
        
        ## some transitions need to be added
        if len(transitions) > 0:
            for mol,line in transitions:
                tr_key = self._transition_key(mol,line)
                tr_arr = np.squeeze(self._flux_arrays[tr_key])
                self._interpolators[tr_key] = RegularGridInterpolator(ranges,tr_arr,**kwargs)
        ## some sizes need to be added
        if len(sizes) > 0:
            for mol,line,frac,beam in sizes:
                sz_key = self._size_key(mol,line,frac,beam)
                sz_arr = np.squeeze(self._size_arrays[sz_key])
                self._interpolators[sz_key] = RegularGridInterpolator(ranges,sz_arr,**kwargs)
            
            
    ####################################################################
    ### MCMC helper functions
    def make_init_positions_walkers(self,nwalkers):
        init_pos = []
        for key in self._keys:
            rng = self.range_dict[key]
            if key in ['xCO','CR'] and len(self._translate[key]['vals'])==1: continue
            if key in ['mass','xCO','CR','gd']:
                init_pos.append(np.random.uniform(np.log10(rng[0]),np.log10(rng[1]),size=nwalkers))
            else:
                init_pos.append(np.random.uniform(rng[0],rng[1],size=nwalkers))
        return init_pos
    
    def return_mcmc_args(self,observables,err_observables,flags,prior_dict=None):
        assert hasattr(self,'_interpolators'),'run "make_interpolators() function first"'
        assert len(observables)==len(self._interpolators.keys()), 'need to have as many interpolators'+\
               ' [{}] as provided observables [{}]'.format(len(self._interpolators.keys()),len(observables))
        if prior_dict is not None:
            return (observables,err_observables,[self._interpolators[ky] for ky in self._interpolators.keys()],
                    flags,copy.deepcopy(self._keys),prior_dict)
        else:
            return (observables,err_observables,[self._interpolators[ky] for ky in self._interpolators.keys()],
                    flags,copy.deepcopy(self._keys),copy.deepcopy(self.range_dict))
                    
                                
    ####################################################################
    ### grid identity changing functions
    def _update_for_young_disks(self):
        ## changing the default minmax ranges
        #self._minmax['mass'] = [1e-4,0.5]
        self._minmax['Rc']   = [5,60]
        self._minmax['star'] = [0.1,11.]
        self._minmax['DS']   = [0.79,0.81]
        self._minmax['CR']   = [1e-18,1e-16]
        self._minmax['xCO']  = [1e-5,1e-4]
        
        ## cropping/extending the ranges as well
        #self._translate_full['mass']['dbkeys'] = ['Mdisk_1Em4','Mdisk_1Em3',
        #                                          'Mdisk_1Em2','Mdisk_1Em1',
        #                                          'Mdisk_5Em1']
        #self._translate_full['mass']['keys'] = ['m4','m3','m2','m1','m51']
        #self._translate_full['mass']['vals'] = [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5] 
        
        self._translate_full['Rc']['dbkeys'] = ['Rc_5AU','Rc_15AU',
                                                'Rc_30AU','Rc_60AU']
        self._translate_full['Rc']['keys'] = ['r5','r15','r30','r60']
        self._translate_full['Rc']['vals'] = [5., 15.,30.,60.]
        
        self._translate_full['star']['dbkeys'] =  ['pale','faint','intermediate','bright'] + ['youngI','youngII']
        self._translate_full['star']['keys'] = ['s0','s1','s2','s3'] + ['s4','s5']
        self._translate_full['star']['vals'] = [0.1,0.25,0.5,1.0] + [3,11]
        
        self._translate_full['DS']['dbkeys'] = ['young']
        self._translate_full['DS']['keys'] = ['d1']
        self._translate_full['DS']['vals'] = [0.8] 
        
        self._translate_full['xCO']['keys'] = ['CO1Em5','CO3Em5','']
        self._translate_full['xCO']['vals'] = [1e-5,3e-5,1e-4]
        
        self._translate_full['CR']['keys'] = ['CR1Em18','CR1Em17','CR1Em16']
        self._translate_full['CR']['vals'] = [1e-18,1e-17,1e-16]
        
    def _update_for_cavity_disks(self):
        ## adding the Rcav parameter range/values
        self._keylist = ['Rcav'] + self._keylist
        self._minmax['Rcav'] = [10,60] ## [au]
        self._translate_full['Rcav'] = {}
        self._translate_full['Rcav']['_ky']    = 'Rcav'
        self._translate_full['Rcav']['dbkeys'] = [10.,30.,60.]
        self._translate_full['Rcav']['keys']   = ['c10','c30','c60']
        self._translate_full['Rcav']['vals']   = [10.,30.,60.]
        self._translate_empty['Rcav'] = {'_ky':'Rcav','keys':[],'dbkeys':[],'vals':[]}
        
        
        ## changing the default minmax ranges
        self._minmax['mass'] = [1e-4,1e-1]
        self._minmax['Rc']   = [30,120]
        self._minmax['star'] = [0.9,1.1]
        
        ## cropping/extending the ranges as well
        self._translate_full['mass']['dbkeys'] = ['Mdisk_1Em4','Mdisk_1Em3',
                                                  'Mdisk_1Em2','Mdisk_1Em1']
        self._translate_full['mass']['keys'] = ['m4','m3','m2','m1']
        self._translate_full['mass']['vals'] = [1e-4,1e-3,1e-2,1e-1] 
        
        self._translate_full['Rc']['dbkeys'] = ['Rc_30AU','Rc_60AU','Rc_120AU']
        self._translate_full['Rc']['keys'] = ['r30','r60','r120']
        self._translate_full['Rc']['vals'] = [30.,60.,120]
        
        self._translate_full['star']['dbkeys'] = ['bright']
        self._translate_full['star']['keys'] = ['s3']
        self._translate_full['star']['vals'] = [1.0] 
                
    ####################################################################
    ### plotting functions           
    def plot_grid_completeness(self,returnfig=False):
        assert self._flux_arrays != {}, 'At least one flux array needs to be created for this function'
        dummy_array = self._flux_arrays[[ky for ky in self._flux_arrays.keys()][0]]
        dimensions = dummy_array.ndim
        self.completeness_map = np.zeros(dummy_array.shape[:2])
        not_nan_map = np.isfinite(dummy_array)
        Ni,Nj = self.completeness_map.shape

        max_completeness = np.prod(not_nan_map.shape[2:])
        ## calculate completeness for each Mdisk,Rc combination
        for i in range(Ni):
            for j in range(Nj):
                self.completeness_map[i,j] = np.sum(not_nan_map[i,j])
                

        ## max and min completeness -- might be useful?
        mmax = np.nanmax(self.completeness_map/max_completeness*100)
        mmin = np.nanmin(self.completeness_map/max_completeness*100)
        ## rework the extent
        masses = np.log10(self._translate['mass']['vals'])
        sizes  = self._translate['Rc']['vals']
        # left  = sizes[0] - 0.5*(sizes[1]-sizes[0])
        # right = sizes[-1] + 0.5*(sizes[-1]-sizes[-2])
        # top   = masses[0] - 0.5*(masses[1]-masses[0])
        # bottom= masses[-1] + 0.5*(masses[-1]-masses[-2])

        fig,ax = plt.subplots(1,1,figsize=(6,4))
        extent = (*self.rng_Rc,*np.log10(self.rng_mdisk))
        ax.imshow(self.completeness_map/max_completeness*100,extent=extent,aspect='auto',
                        cmap=cm.viridis,origin='lower')
        ## size ticks
        xpixel = (sizes[-1] - sizes[0])/len(sizes)
        xticks = [sizes[0]+0.5*xpixel+i*xpixel for i in range(len(sizes))]
        ax.set_xticks(xticks)
        ax.set_xticklabels(['{:.0f}'.format(s) for s in sizes])
        ## mass ticks
        ypixel = (masses[-1] - masses[0])/len(masses)
        yticks = [masses[0]+0.5*ypixel+i*ypixel for i in range(len(masses))]
        ax.set_yticks(yticks)
        ax.set_yticklabels(['{:.0f}'.format(m) for m in masses])
        ## adding percentages
        for i,yp in enumerate(yticks):
            for j,xp in enumerate(xticks):
                ax.annotate('{:.0f}%'.format(self.completeness_map[i,j]/max_completeness*100),(xp,yp),
                             ha='center',va='center',fontsize=13,color='C1')
        ax.set_xlabel(r'R$_{\rm c}$ [au]',fontsize=15)
        ax.set_ylabel(r'log$_{10}$ M$_{\rm disk}$ [M$_{\odot}$]',fontsize=15)
        plt.tight_layout()
        if returnfig:
            return fig,ax
        else:
            plt.show()
    
    def plot_axis_completeness(self,mass,Rc,verbose=False,returnfig=False):
        ''' for a given mdisk, rc point, plot how complete each other
            parameter is (barplot)s'''
        from matplotlib import patches
        
        assert self._flux_arrays != {}, 'At least one flux array needs to be created for this function'
        dummy_array = self._flux_arrays[[ky for ky in self._flux_arrays.keys()][0]]

        if mass not in self._translate['mass']['vals']:
            print('mass {:.1e} not in modelgrid'.format(mass))
        if Rc not in self._translate['Rc']['vals']:
            print('size {:.1e} not in modelgrid'.format(Rc))

        iM = self._translate['mass']['vals'].index(mass)
        jR = self._translate['Rc']['vals'].index(Rc)
        axis = np.isfinite(dummy_array)[iM,jR]
        Ntot = np.prod(axis.shape)

        wbar = 0.9
        fig,ax = plt.subplots(1,1,figsize=(6,4))
        for ix,key in enumerate(self._keys[2:]):
            included_vals = self._translate[key]['vals']
            Ntot_per_val = Ntot / len(included_vals)
            ## setting up the plotting parameters
            yp,xp = 0,ix+1-0.5*wbar
            
            colors = ['C0','C1','C2','C3','C4','C5','C6','C7']
            ##iterate over the axis
            for val,valarr,clr in zip(included_vals,np.rollaxis(axis, ix),colors):
                ## calculate completeness
                completeness = np.sum(valarr)/Ntot_per_val
                if verbose: print(key,val,completeness)
                ## included patch
                included = patches.Rectangle((xp,yp),wbar,completeness,
                                             linewidth=0,color=clr)
                ax.add_patch(included)
                ## excluded patch
                if completeness < 1:
                    excluded = patches.Rectangle((xp,yp+completeness),wbar,1-completeness,
                                                 linewidth=0,color='gray')
                    ax.add_patch(excluded)
                yp +=1
                                
        ### fixing up the figure
        ax.set_xlim(wbar*0.5,len(self._keys[2:])+1-wbar*0.5)
        ax.set_ylim(0,np.max(axis.shape)+0.5)
        ax.set_yticks([])
        ax.set_xticks([1+i for i in range(len(self._keys[2:]))])
        ax.set_xticklabels(self._keys[2:])
        #annotate full completeness
        ax.annotate('full completeness: {:.1f}%'.format(np.sum(axis)/Ntot*100),
                    (0.03,0.91),xycoords='axes fraction',fontsize=11)

        plt.tight_layout()
        if returnfig:
            return fig,ax
        else:
            plt.show()
 
## simplified class for the Herbig model grid in Stapper et al. 2024
# - (https://ui.adsabs.harvard.edu/abs/2024A%26A...682A.149S/abstract)
class Stapper2024_modelgrid_interface():
    ## list of model keys
    _keylist = ['logmass','Lstar','gamma','psi','hc','Rc','inc']
    ## maximum ranges of all parameters
    _minmax  = {'logmass':  [-5.,-0.5],  # [Msun]
                'Rc'   : [5.,200.],       # [au]
                'Lstar': [5.,50.],        # [Lsun]
                'gamma': [0.4,1.2],     # [-]
                'psi'  : [0.1,0.2],     # [-]
                'hc'   : [0.05,0.4],    # [rad]
                'inc'  : [10.,70.]}        # [deg]
    ## translation dictionary
    _values_full ={'logmass': np.array([-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5]),
                   'Rc'     : np.array([5.,10.,30.,60.,200.]),
                   'Lstar'  : np.array([5,10,20,50]),
                   'gamma'  : np.array([0.4,0.8,1.2]),
                   'psi'    : np.array([0.1,0.2]),
                   'hc'     : np.array([0.05,0.2,0.4]),
                   'inc'    : np.array([10,40,70])}
              
    delimiter = '_'
    
    def __init__(self,path_to_table_Stapper2024=os.path.join('.','J_A+A_682_A149','models.dat'),
                      rng_logmass=None,rng_Rc=None,rng_Lstar=None,rng_gamma=None,
                      rng_psi=None,rng_hc=None,rng_inc=None):
        
        ## set requested ranges
        self.rng_logmass = rng_logmass
        self.rng_Rc    = rng_Rc
        self.rng_Lstar = rng_Lstar
        self.rng_gamma = rng_gamma
        self.rng_psi   = rng_psi
        self.rng_hc    = rng_hc
        self.rng_inc    = rng_inc
        if rng_logmass is None: self.rng_logmass = self._minmax['logmass']
        if rng_Lstar is None: self.rng_Lstar = self._minmax['Lstar']
        if rng_gamma is None: self.rng_gamma = self._minmax['gamma']
        if rng_psi is None: self.rng_psi = self._minmax['psi']
        if rng_hc is None: self.rng_hc = self._minmax['hc']
        if rng_Rc is None: self.rng_Rc = self._minmax['Rc']
        if rng_inc is None: self.rng_inc = self._minmax['inc']
        self._ranges = {'logmass':self.rng_logmass,
                        'Lstar'  :self.rng_Lstar,
                        'gamma'  :self.rng_gamma,
                        'psi'    :self.rng_psi,
                        'hc'     :self.rng_hc,
                        'Rc'     :self.rng_Rc,
                        'inc'    :self.rng_inc}
        

        ## check if the table is there
        assert os.path.isfile(path_to_table_Stapper2024),'could not find the Stapper+2024 table at [{}]'.format(path_to_table_Stapper2024)
        
        full_flux_lists = {'12CO_21':[],'12CO_32':[],'13CO_21':[],'13CO_32':[],'C18O_21':[],'C18O_32':[],
                            'C17O_21':[],'C17O_32':[],'13C18O_21':[],'13C18O_32':[],'13C17O_21':[],'13C17O_32':[]}
        full_sizes_lists = {'R90_12CO_21':[],'R90_12CO_32':[],'R90_13CO_21':[],'R90_13CO_32':[],
                            'R90_C18O_21':[],'R90_C18O_32':[],'R90_C17O_21':[],'R90_C17O_32':[],
                            'R90_13C18O_21':[],'R90_13C18O_32':[],'R90_13C17O_21':[],'R90_13C17O_32':[]}
        
        keys = ['12CO_21','12CO_32','13CO_21','13CO_32','C18O_21','C18O_32',
                'C17O_21','C17O_32','13C18O_21','13C18O_32','13C17O_21','13C17O_32']
    
        ## loading in the table
        with open(path_to_table_Stapper2024,'r') as table:
            for line in table:
                flux_and_size = line[:-1].split()[7:]
                assert len(flux_and_size)==2*len(keys)
                for j,key in enumerate(keys):
                    full_flux_lists[key].append(float(flux_and_size[2*j]))
                    full_sizes_lists['R90_'+ key].append(float(flux_and_size[2*j+1]))
    
        ## converting lists to arrays of the right dimensionality
        self.full_flux_arrays  = {}
        self.full_sizes_arrays = {}
        for key,arr in full_flux_lists.items():
            self.full_flux_arrays[key] = np.array(full_flux_lists[key]).reshape(10,4,3,2,3,5,3)
        for key,arr in full_sizes_lists.items():
            self.full_sizes_arrays[key] = np.array(full_sizes_lists[key]).reshape(10,4,3,2,3,5,3)
    
        ## set available transitions
        self.all_transitions = [['12CO','21'],['12CO','32'],
                                ['13CO','21'],['13CO','32'],
                                ['C18O','21'],['C18O','32'],
                                ['C17O','21'],['C17O','32'],
                                ['13C18O','21'],['13C18O','32'],
                                ['13C17O','21'],['13C17O','32']]
        ## set available sizes (all R90, no beam)
        self.all_sizes = copy.deepcopy(self.all_transitions)
        ## shorthands for checking
        self.molecules = [tr[0] for tr in self.all_transitions]
        self.lines     = ['21','32']

        ## 
        
        ## initialize the flux arrays
        self._flux_arrays = {}
        
        ## initialize the size arrays
        self._size_arrays = {}
        
        ## initialize the interpolators
        self._interpolators = {}
    
    ###################################
    ## integrity checkers
    def _check_transitions(self,transitions):
        assert isinstance(transitions,list),'transitions must be a list of the form [[mol1,line1],[mol2,line2],..]'
        ## check shape
        for entry in transitions:
            assert len(entry)==2,'problem with {}: each entry must consist of [mol,line]'.format(entry)
        checked_transitions = []
        for mol,line in transitions:
            if mol in self.molecules and line in self.lines:
                checked_transitions.append(True)
        assert all(checked_transitions), 'one or more of the requested transitions are not in the database'

    def _crosscheck_with_arrays(self,transitions,flux=True):
        crosscheck = [False]*len(transitions)
        for i,(mol,line) in enumerate(transitions):
            if flux:
                tr_key = self._transition_key(mol,line)
                arrays = self._flux_arrays
            else:
                tr_key = self._size_key(mol,line)
                arrays = self._size_arrays
            if tr_key in arrays.keys():
                crosscheck[i] = True
            else:
                txt = 'flux' if flux else 'size'
                print('no {} array for {} --> cannot make an interpolator'.format(txt,[mol,line]))
        assert all(crosscheck), 'cannot make an interpolator for one or more of transitions'
    
    ##################################
    ## interpretors
    def _transition_key(self,mol,line):
        return mol+self.delimiter+line
    def _size_key(self,mol,line):
        return 'R90'+self.delimiter+mol+self.delimiter+line
        
    ##################################
    ## constructors
    def limit_parameter_space(self):
        indices = []
        self.values = {}
        for key,rng in zip(self._keylist,[self.rng_logmass,self.rng_Lstar,self.rng_gamma,
                                          self.rng_psi,self.rng_hc,self.rng_Rc,self.rng_inc]):
            minn,maxx = rng
            #print(key,rng,self._values[key])
            imi = np.argmin(np.abs(minn-self._values_full[key]))
            if self._values_full[key][imi] > minn: imi -=1
            ima = np.argmin(np.abs(maxx-self._values_full[key]))
            if self._values_full[key][imi] < maxx: ima +=1
            #print(imi,ima)
            indices.append([max(imi,0),min(ima,len(self._values_full[key]))])
            self.values[key] = self._values_full[key][max(imi,0):min(ima,len(self._values_full[key]))]
        return indices

    
    def make_flux_arrays(self,transitions,update=False):
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        self._check_transitions(transitions)
        print(transitions)
        
        ## remove entries from transitions that have already been done
        if not update:
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._flux_arrays.keys():
                    print('array for {} already present, skipping it'.format(transitions[i]))
                    del transitions[i]
        if len(transitions)==0: ## all transitions are already there
            return
        print('checked transitions')

        ### select relevant parameter space
        indices = self.limit_parameter_space()
        
        ### select the subset of relevant fluxes
        ind = indices
        for mol, line in transitions:
            lkey = self._transition_key(mol,line)
            arr = self.full_flux_arrays[lkey]
            self._flux_arrays[self._transition_key(mol,line)] = arr[ind[0][0]:ind[0][1],
                                                                    ind[1][0]:ind[1][1],
                                                                    ind[2][0]:ind[2][1],
                                                                    ind[3][0]:ind[3][1],
                                                                    ind[4][0]:ind[4][1],
                                                                    ind[5][0]:ind[5][1],
                                                                    ind[6][0]:ind[6][1]]               
            print(' * made flux array for [{},{}]'.format(mol,line))
        print('done!')

    def make_size_arrays(self,transitions,update=False):
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        self._check_transitions(transitions)
        
        ## remove entries from transitions that have already been done
        if not update:
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._size_arrays.keys():
                    print('array for {} already present, skipping it'.format(transitions[i]))
                    del transitions[i]
        if len(transitions)==0: ## all transitions are already there
            return
        print('checked transitions')

        ### select relevant parameter space
        indices = self.limit_parameter_space()
        ### select the subset of relevant fluxes
        ind = indices
        for mol, line in transitions:
            lkey = self._size_key(mol,line)
            arr = self.full_sizes_arrays[lkey]
            self._size_arrays[self._size_key(mol,line)] = arr[ind[0][0]:ind[0][1],
                                                              ind[1][0]:ind[1][1],
                                                              ind[2][0]:ind[2][1],
                                                              ind[3][0]:ind[3][1],
                                                              ind[4][0]:ind[4][1],
                                                              ind[5][0]:ind[5][1],
                                                              ind[6][0]:ind[6][1]]               
            print(' * made size array for [{},{}]'.format(mol,line))
        print('done!')

    def make_interpolators(self,transitions,sizes=[],update=False,kwargs = {'method':'linear','bounds_error':False,'fill_value':None}):
        #### process provided transitions
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        self._check_transitions(transitions)
        self._crosscheck_with_arrays(transitions,flux=True)
        if len(sizes)>0:
            if len(sizes)==2 and isinstance(sizes[0],str):
                sizes = [sizes]
            self._crosscheck_with_arrays(sizes,flux=False)
        
        ## filter out the keys that have only a single value
        firstkey =  self._transition_key(*transitions[0])
        keys = [key for key,i in zip(self._keylist,self._flux_arrays[firstkey].shape) if i !=1]
        
        ## make the parameter ranges for the interpolators 
        ranges = []
        for ky in keys:
            ranges.append(self.values[ky])
        ranges = tuple(ranges)
        
        if not update:
            ## remove entries from transitions that have already been done
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._interpolators.keys():
                    del transitions[i]
            ## remove entries from sizes that have already been done
            for i,(mol,line) in enumerate(sizes):
                if self._size_key(mol,line) in self._interpolators.keys():
                    del sizes[i]
        
        ## everything is already there
        if len(transitions)==0 and len(sizes)==0:
            return
        
        ## some transitions need to be added
        if len(transitions) > 0:
            for mol,line in transitions:
                tr_key = self._transition_key(mol,line)
                tr_arr = np.squeeze(self._flux_arrays[tr_key])
                self._interpolators[tr_key] = RegularGridInterpolator(ranges,tr_arr,**kwargs)
        ## some sizes need to be added
        if len(sizes) > 0:
            for mol,line in sizes:
                sz_key = self._size_key(mol,line)
                sz_arr = np.squeeze(self._size_arrays[sz_key])
                self._interpolators[sz_key] = RegularGridInterpolator(ranges,sz_arr,**kwargs)
            
            
    ####################################################################
    ### MCMC helper functions
    def make_init_positions_walkers(self,nwalkers):
        init_pos = []
        for key in self._keylist:
            rng = self._ranges[key]
            init_pos.append(np.random.uniform(rng[0],rng[1],size=nwalkers))
        return init_pos
    
    def return_mcmc_args(self,observables,err_observables,flags):
        assert hasattr(self,'_interpolators'),'run "make_interpolators() function first"'
        assert len(observables)==len(self._interpolators.keys()), 'need to have as many interpolators'+\
               ' [{}] as provided observables [{}]'.format(len(self._interpolators.keys()),len(observables))
        return (observables,err_observables,[self._interpolators[ky] for ky in self._interpolators.keys()],
                flags,copy.deepcopy(self._keylist),copy.deepcopy(self._ranges))
 

## simplified class for the CO isotopologue models in Miotello et al. 2016
# - (https://ui.adsabs.harvard.edu/abs/2024A%26A...682A.149S/abstract)
class Miotello2016_modelgrid_interface():
    ## list of model keys
    _keylist = ['logmass','Rc','gamma','hc','psi']
    ## maximum ranges of all parameters
    _minmax  = {'logmass': [-5.,-1],   # [Msun]
                'Rc'   :   [30.,200.], # [au]
                'gamma': [0.8,1.5],    # [-]
                'psi'  : [0.1,0.2],    # [-]
                'hc'   : [0.1,0.2]}    # [rad]
    ## translation dictionary
    _values_full ={'Rc'     : np.array([30.,60.,200.]),
                   'gamma'  : np.array([0.8,1,1.5]),
                   'hc'     : np.array([0.1,0.2]),
                   'psi'    : np.array([0.1,0.2]),
                   'logmass': np.array([-5,-4,-3.3,-3,-2.3,-2,-1])}
              
    delimiter = '_'
    
    ## all frequencies in GHz
    freqs = {'12CO_10': 115.2711594e9,
             '12CO_21': 230.5379119e9,
             '12CO_32': 345.7960004e9,
             '12CO_65': 691.4730732e9,
             '13CO_10': 110.2013542798e9,
             '13CO_21': 220.3986841281e9,
             '13CO_32': 330.5879652218e9,
             '13CO_65': 661.0672766472e9,
             'C18O_10': 109.7821734e9,
             'C18O_21': 219.5603541e9,
             'C18O_32': 329.3305525e9,
             'C18O_65': 658.5532782e9,
             'C17O_10': 112.3592837e9,
             'C17O_21': 224.7143850e9,
             'C17O_32': 337.0611298e9,
             'C17O_65': 674.0093443e9}
    
    def __init__(self,path_to_table_Miotello2016=os.path.join('.','J_A+A_594_A85'),
                      star='TTauri',inclination=10,
                      rng_logmass=None,rng_Rc=None,rng_gamma=None,
                      rng_psi=None,rng_hc=None):
        ## check the input
        assert os.path.isdir(path_to_table_Miotello2016),'path [{}] does not exist'.format(path_to_table_Miotello2016)
        assert inclination in [10,80], 'inclination must either be 10 or 80'
        
        
        ## set requested ranges
        self.rng_Rc    = rng_Rc
        self.rng_gamma = rng_gamma
        self.rng_hc    = rng_hc
        self.rng_psi   = rng_psi
        self.rng_logmass = rng_logmass
        
        if rng_Rc is None: self.rng_Rc = self._minmax['Rc']
        if rng_gamma is None: self.rng_gamma = self._minmax['gamma']
        if rng_hc is None: self.rng_hc = self._minmax['hc']
        if rng_psi is None: self.rng_psi = self._minmax['psi']
        if rng_logmass is None: self.rng_logmass = self._minmax['logmass']
        self._ranges = {'Rc'     :self.rng_Rc,
                        'gamma'  :self.rng_gamma,
                        'hc'     :self.rng_hc,
                        'psi'    :self.rng_psi,
                        'logmass':self.rng_logmass}
        

        ## check if the table is there
        if star=='TTauri':
            tablefile = 'tablea4.dat'
        elif star=='Herbig':
            tablefile='tablea5.dat'
        else:
            raise ValueError("star must either be 'TTauri' or 'Herbig'")
            
        tablefile  = os.path.join(path_to_table_Miotello2016,tablefile)
        assert os.path.isfile(tablefile),'could not find model table at [{}]'.format(tablefile)
        
        ## loading in the table and converting to the right dimensionality
        keys = ['Rc','gamma','hc','psi','Mdisk','I870um_10','I870um_80']
        for mol in ['12CO','13CO','C18O','C17O']:
            for tr in ['10','21','32','65']:
                keys += ['I{}_{}_10'.format(mol,tr),'I{}_{}_80'.format(mol,tr),]

        keys += ['ICI_3p1_3p0_10','ICI_3p1_3p0_80','ICI_3p2_3p1_10','ICI_3p2_3p1_80']

        data = np.genfromtxt(tablefile,names=keys,dtype=float)
        maps = {'Rc':{'30.0':0,'60.0':1,'200.0':2},
                'gamma':{'0.8':0,'1.0':1,'1.5':2},
                'hc':{'0.1':0,'0.2':1},
                'psi':{'0.1':0,'0.2':1},
                'Mdisk':{'-5.0':0,'-4.0':1,'-3.3':2,'-3.0':3,'-2.3':4,'-2.0':5,'-1.0':6}}

        full_flux_arrays = {}
        for key in keys[5:]:
            if inclination==10. and not key.endswith('10'): continue
            if inclination==80. and not key.endswith('80'): continue
            full_flux_arrays[key] = np.zeros((3,3,2,2,7))

        for j,line in enumerate(data):
            Rc    = line['Rc']
            gamma = line['gamma'] 
            hc    = line['hc']
            psi   = line['psi']
            Mdisk = line['Mdisk']

            ir,iy,ih = maps['Rc']['{:.1f}'.format(Rc)],maps['gamma']['{:.1f}'.format(gamma)],maps['hc']['{:.1f}'.format(hc)],
            ip,im = maps['psi']['{:.1f}'.format(psi)],maps['Mdisk']['{:.1f}'.format(np.log10(Mdisk))]

            for key in keys[5:]:
                if inclination==10. and not key.endswith('10'): continue
                if inclination==80. and not key.endswith('80'): continue
                full_flux_arrays[key][ir,iy,ih,ip,im] = line[key]
                
        self.full_flux_arrays = {}
        for key,arr in full_flux_arrays.items():
            if 'um' in key:
                skey = 'CONT_870'
            elif '3p2' in key:
                skey = 'CI_21'
            elif '3p0' in key:
                skey  = 'CI_10'
            else:
                a,b,_  = key.split('_')
                skey = a[1:]+'_'+b
            self.full_flux_arrays[skey] = np.rollaxis(arr,4,0) ## have mass as the first axis
                
        ## set available transitions
        self.all_transitions = [['CONT',870.],
                                ['12CO','10'],['12CO','21'],['12CO','32'],['12CO','65'],
                                ['13CO','10'],['13CO','21'],['13CO','32'],['13CO','65'],
                                ['C18O','10'],['C18O','21'],['C18O','32'],['C18O','65'],
                                ['C17O','10'],['C17O','21'],['C17O','32'],['C17O','65']]
        
        ## shorthands for checking
        self.molecules = [tr[0] for tr in self.all_transitions]
        self.lines     = ['10','21','32','65']

        ## 
        
        ## initialize the flux arrays
        self._flux_arrays = {}
        
        ## initialize the interpolators
        self._interpolators = {}
    
    ###################################
    ## integrity checkers
    def _check_transitions(self,transitions):
        assert isinstance(transitions,list),'transitions must be a list of the form [[mol1,line1],[mol2,line2],..]'
        ## check shape
        for entry in transitions:
            assert len(entry)==2,'problem with {}: each entry must consist of [mol,line]'.format(entry)
        checked_transitions = []
        for mol,line in transitions:
            if mol in self.molecules and line in self.lines:
                checked_transitions.append(True)
        assert all(checked_transitions), 'one or more of the requested transitions are not in the database'

    def _crosscheck_with_arrays(self,transitions,flux=True):
        crosscheck = [False]*len(transitions)
        for i,(mol,line) in enumerate(transitions):
            tr_key = self._transition_key(mol,line)
            arrays = self._flux_arrays
        
            if tr_key in arrays.keys():
                crosscheck[i] = True
            else:
                txt = 'flux' 
                print('no {} array for {} --> cannot make an interpolator'.format(txt,[mol,line]))
        assert all(crosscheck), 'cannot make an interpolator for one or more of transitions'
    
    ##################################
    ## interpretors
    def _transition_key(self,mol,line):
        return mol+self.delimiter+line
        
    ################################## _keylist = ['Rc','gamma','hc','psi','logmass',]
    
    ## constructors
    def limit_parameter_space(self):
        indices = []
        self.values = {}
        for key,rng in zip(self._keylist,[self.rng_logmass,self.rng_Rc,self.rng_gamma,self.rng_psi,
                                          self.rng_hc]):
            minn,maxx = rng
            imi = np.argmin(np.abs(minn-self._values_full[key]))
            if self._values_full[key][imi] > minn: imi -=1
            ima = np.argmin(np.abs(maxx-self._values_full[key]))
            if self._values_full[key][imi] < maxx: ima +=1
            indices.append([max(imi,0),min(ima,len(self._values_full[key]))])
            self.values[key] = self._values_full[key][max(imi,0):min(ima,len(self._values_full[key]))]
        return indices

    
    def make_flux_arrays(self,transitions,update=False):
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        self._check_transitions(transitions)
        print(transitions)
        
        ## remove entries from transitions that have already been done
        if not update:
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._flux_arrays.keys():
                    print('array for {} already present, skipping it'.format(transitions[i]))
                    del transitions[i]
        if len(transitions)==0: ## all transitions are already there
            return
        print('checked transitions')

        ### select relevant parameter space
        indices = self.limit_parameter_space()
        
        ### select the subset of relevant fluxes
        ind = indices
        for mol, line in transitions:
            lkey = self._transition_key(mol,line)
            arr = KtoJy(self.full_flux_arrays[lkey],self.freqs[lkey]/1e9)
            self._flux_arrays[self._transition_key(mol,line)] = arr[ind[0][0]:ind[0][1],
                                                                    ind[1][0]:ind[1][1],
                                                                    ind[2][0]:ind[2][1],
                                                                    ind[3][0]:ind[3][1],
                                                                    ind[4][0]:ind[4][1]
                                                                    ]               
            print(' * made flux array for [{},{}]'.format(mol,line))
        print('done!')

    def make_interpolators(self,transitions,update=False,kwargs = {'method':'linear','bounds_error':False,'fill_value':None}):
        #### process provided transitions
        ## check if only a single transition
        if len(transitions)==2 and isinstance(transitions[0],str):
            transitions = [transitions]
        self._check_transitions(transitions)
        self._crosscheck_with_arrays(transitions,flux=True)
        
        ## filter out the keys that have only a single value
        firstkey =  self._transition_key(*transitions[0])
        keys = [key for key,i in zip(self._keylist,self._flux_arrays[firstkey].shape) if i !=1]
        
        ## make the parameter ranges for the interpolators 
        ranges = []
        for ky in keys:
            ranges.append(self.values[ky])
        ranges = tuple(ranges)
        
        if not update:
            ## remove entries from transitions that have already been done
            for i,(mol,line) in enumerate(transitions):
                if self._transition_key(mol,line) in self._interpolators.keys():
                    del transitions[i]
            
        ## everything is already there
        if len(transitions)==0:
            return
        
        ## some transitions need to be added
        if len(transitions) > 0:
            for mol,line in transitions:
                tr_key = self._transition_key(mol,line)
                tr_arr = np.squeeze(self._flux_arrays[tr_key])
                self._interpolators[tr_key] = RegularGridInterpolator(ranges,tr_arr,**kwargs)
            
            
    ####################################################################
    ### MCMC helper functions
    def make_init_positions_walkers(self,nwalkers):
        init_pos = []
        for key in self._keylist:
            rng = self._ranges[key]
            init_pos.append(np.random.uniform(rng[0],rng[1],size=nwalkers))
        return init_pos
    
    def return_mcmc_args(self,observables,err_observables):
        assert hasattr(self,'_interpolators'),'run "make_interpolators() function first"'
        assert len(observables)==len(self._interpolators.keys()), 'need to have as many interpolators'+\
               ' [{}] as provided observables [{}]'.format(len(self._interpolators.keys()),len(observables))
        flags = ['f']*len(observables)
        return (observables,err_observables,[self._interpolators[ky] for ky in self._interpolators.keys()],
                flags,copy.deepcopy(self._keylist),copy.deepcopy(self._ranges))
 

 
########################################################################
## Helper functions
def _in_range(val,rng,log=False):
    if hasattr(rng,'__iter__'):
        if log:
            return rng[0] <= 10**val <= rng[1]
        return rng[0] <= val <= rng[1]
    else:
        return float(val)==float(rng)
    
def KtoJy(I,freq,beam=10):
    ## based on Bruderer+2013, appendix B
    # I in [K km/s]; freq in [GHz], beam in ["]
    return 8.18e-7 * freq**2 * beam**2 * I
            
########################################################################
## MCMC functions

##### priors
## basic priors that can be included
def uniform_prior(val,minval,maxval,log=False):
    if _in_range(val,[minval,maxval],log=log):
        return 0
    else:
        return -np.inf

def normal_prior(val,minval,maxval,obsval,obserr,log=False):
    if not _in_range(val,[minval,maxval],log=log): ## truncate prior at model domain
        return -np.inf
    if log: ## if you want to do the prior is log10 space instead
        if val <= obsval:
            obserr = np.log10(obsval) - np.log10(obsval-obserr)
        else:
            obserr = np.log10(obsval-obserr) - np.log10(obsval)    
        obsval = np.log10(obsval)
        
    return np.log(1.0/(np.sqrt(2*np.pi)*obserr))-0.5*(obsval-val)**2/obserr**2

def asymm_normal_prior(val,minval,maxval,obsval,obserr_low,obserr_high,log=False):
    if not _in_range(val,[minval,maxval],log=log): ## truncate prior at model domain
        return -np.inf
    if val <= obsval:
        obserr = obserr_low
    else:
        obserr = obserr_high
    
    if log: ## if you want to do the prior is log10 space instead
        if val <= obsval:
            obserr = np.log10(obsval) - np.log10(obsval-obserr)
        else:
            obserr = np.log10(obsval-obserr) - np.log10(obsval)    
        obsval = np.log10(obsval)
        
    return np.log(1.0/(np.sqrt(2*np.pi)*obserr))-0.5*(obsval-val)**2/obserr**2
    

    
# - default one
def log_prior(theta,keys,range_dict,Lstar_obs_info=None,Rcav_obs_info=None):
    if Rcav_obs_info is not None and 'Rcav' not in keys:
        Rcav_obs_info = None
        
    if Rcav_obs_info is not None:
        Rcav_obs,err_Rcav = Rcav_obs_info     
    if Lstar_obs_info is not None:
        Lstar,errL = Lstar_obs_info
    checks = []
    for val, param in zip(theta,keys):
        checks.append(_in_range(val,range_dict[param],log=param in ['mass','xCO','CR','gd']))   
    if not all(checks):
        return -np.inf
    if Lstar_obs_info is not None:
        L = theta[keys.index('star')]
        return np.log(1.0/(np.sqrt(2*np.pi)*errL))-0.5*(Lstar-L)**2/errL**2
    if Rcav_obs_info is not None:
        Rcav = theta[keys.index('Rcav')]
        return np.log(1.0/(np.sqrt(2*np.pi)*err_Rcav))-0.5*(Rcav_obs-Rcav)**2/err_Rcav**2
    
    
    return 0
# - updated default one (previous one will be deprecated)
def log_prior_v2(theta,keys,prior_dict):
    lg_pr = 0
    for val,param in zip(theta,keys):
        prior_info = prior_dict[param]
        
        if prior_info['type'].lower()=='uniform': ## use a uniform prior
            lg_pr += uniform_prior(val,*prior_info['values'],log = param in ['mass','xCO','CR','gd'])

        elif prior_info['type'].lower() in ['gaussian','normal']:
            lg_pr += normal_prior(val,*prior_info['values']+prior_info['obsvalues'],
                                  log = param in ['mass','xCO','CR','gd'])

        elif prior_info['type'].lower() in ['asymm-gaussian','asymm-normal']:
            lg_pr += asymm_normal_prior(val,*prior_info['values']+prior_info['obsvalues'],
                                        log = param in ['mass','xCO','CR','gd'])


        else:
            raise KeyError('unknown prior type {}'.format(prior_info['type']))
    
    return lg_pr    
    
    
# - Rc from Rco using the equation from Trapman et al. 2023
def log_prior_Rc(theta,keys,range_dict,Lstar_obs_info=None,Rco_obs_info = None):
    if Lstar_obs_info is not None:
        Lstar,errL = Lstar_obs_info
        
    checks = []
    for val, param in zip(theta,keys):
        checks.append(_in_range(val,range_dict[param],log=param in ['mass','xCO','CR','gd']))   
    if not all(checks):
        return -np.inf
    lg_prior = 0
    
    if Lstar_obs_info is not None:
        L = theta[keys.index('star')]
        lg_prior += np.log(1.0/(np.sqrt(2*np.pi)*errL))-0.5*(Lstar-L)**2/errL**2    
    if Rco_obs_info is not None:
        if len(Rco_obs_info)==2:
            Rco,errRco = Rco_obs_info
            L = theta[keys.index('star')]
        else:
            Rco,errRco,L = Rco_obs_info
        Rc = theta[keys.index('Rc')]
        M  = 10**theta[keys.index('mass')]
        
        Rco_est = Rc * np.real(lambertw(9.862*10**(7+0.53*np.log10(L))* M**(0.7+0.08*np.log10(L))*(Rc)**-2))
        
        ## based on the analytical solution in submitted paper
        lg_prior += np.log(1.0/(np.sqrt(2*np.pi)*errRco))-0.5*(Rco-Rco_est)**2/errRco**2 
        
    return lg_prior
   
# - prior for the Herbig grid (very similar to the default one
def log_prior_herbig(theta,keys,range_dict,Lstar_obs_info=None,inc_obs_info=None,H100_obs_info=None):
    if Lstar_obs_info is not None:
        Lstar,errL = Lstar_obs_info
    if inc_obs_info is not None:
        inc_obs,err_inc_obs = inc_obs_info
    if H100_obs_info is not None:
        H100_obs,err_H100 = H100_obs_info
        
    checks = []
    for val, param in zip(theta,keys):
        checks.append(_in_range(val,range_dict[param],log=False))   
    if not all(checks):
        return -np.inf
        
    else:
        prior_score = 0    
        if Lstar_obs_info is not None:
            L = theta[keys.index('Lstar')]
            prior_score += np.log(1.0/(np.sqrt(2*np.pi)*errL))-0.5*(Lstar-L)**2/errL**2
        if inc_obs_info is not None:
            inc_model = theta[keys.index('inc')]
            prior_score += np.log(1.0/(np.sqrt(2*np.pi)*err_inc_obs))-0.5*(inc_obs-inc_model)**2/err_inc_obs**2
           
        if H100_obs_info is not None:
            hc = theta[keys.index('hc')]
            psi = theta[keys.index('psi')]
            Rc = theta[keys.index('Rc')]
            H100_model = 100*hc*(100/Rc)**psi
            
            prior_score += np.log(1.0/(np.sqrt(2*np.pi)*err_H100))-0.5*(H100_obs-H100_model)**2/err_H100**2
            
        return prior_score
#####
    


##### log likelihood functions
# - the default one
def log_likelihood(theta,observables,err_observables,interpolators,flags,
                   method='nearest',ratios=None,dist=150):
    ### fluxes
    score = 0
    for flag,obs,err_obs,interpolator in zip(flags,observables,err_observables,interpolators):
        model = interpolator([*theta],method=method)[0]
        if flag == 'f':
            model *= 4*np.pi*dist**2 ## flux to line luminosity
            ## set negative fluxes to zero
            if obs < 0: obs =0
        ## calculate likelihood
        score += -0.5*(obs - model)**2/err_obs**2
    
    ### flux ratios    
    if ratios is not None: ## include line ratios in fit
        for ratio_ids in ratios: ## list of the form [(flux_i,flux_j),..]
            fid_1,fid_2 = ratio_ids
            flux_1,flux_2 = fluxes[fid_1],fluxes[fid_2]
            if flux_1 <0: flux_1 = 0.1*err_fluxes[fid_1]  ## assume fluxes cannot become negative
            if flux_1 <=0: flux_2 = 0.1*err_fluxes[fid_2] ## so set them to a statistically insignificant point above 0
            flux_ratio = flux_1/flux_2
            
            #if not np.isfinite(flux_ratio):
            #    return -np.inf
            err_flux_ratio = flux_ratio*np.sqrt(err_fluxes[fid_1]**2/fluxes[fid_1]**2 +\
                                                err_fluxes[fid_2]**2/fluxes[fid_2]**2)
            model_1 = interpolators[fid_1]([*theta],method=method)[0]
            model_2 = interpolators[fid_2]([*theta],method=method)[0]
            model_ratio = model_1/model_2
            
            score += -0.5*(flux_ratio - model_ratio)**2/err_flux_ratio**2
                
    if np.isnan(score): ## this is for missing models, needs to be fixed at a later point
        return -np.inf
    else:
        return score
        
# - the default one
def log_likelihood_herbig(theta,observables,err_observables,interpolators,flags,
                          method='nearest',ratios=None):
    ### fluxes
    score = 0
    for flag,obs,err_obs,interpolator in zip(flags,observables,err_observables,interpolators):
        model = interpolator([*theta],method=method)[0]
        if flag == 'f':
            #model *= 4*np.pi*150**2 ## Herbigs values are already line luminosities
            ## set negative fluxes to zero
            if obs < 0: obs =0
        ## calculate likelihood
        score += -0.5*(obs - model)**2/err_obs**2
    
    ### flux ratios    
    if ratios is not None: ## include line ratios in fit
        for ratio_ids in ratios: ## list of the form [(flux_i,flux_j),..]
            fid_1,fid_2 = ratio_ids
            flux_1,flux_2 = fluxes[fid_1],fluxes[fid_2]
            if flux_1 <0: flux_1 = 0.1*err_fluxes[fid_1]  ## assume fluxes cannot become negative
            if flux_1 <=0: flux_2 = 0.1*err_fluxes[fid_2] ## so set them to a statistically insignificant point above 0
            flux_ratio = flux_1/flux_2
            
            #if not np.isfinite(flux_ratio):
            #    return -np.inf
            err_flux_ratio = flux_ratio*np.sqrt(err_fluxes[fid_1]**2/fluxes[fid_1]**2 +\
                                                err_fluxes[fid_2]**2/fluxes[fid_2]**2)
            model_1 = interpolators[fid_1]([*theta],method=method)[0]
            model_2 = interpolators[fid_2]([*theta],method=method)[0]
            model_ratio = model_1/model_2
            
            score += -0.5*(flux_ratio - model_ratio)**2/err_flux_ratio**2
                
    if np.isnan(score): ## this is for missing models, needs to be fixed at a later point
        return -np.inf
    else:
        return score
#####

##### log probabilities  
# -  the default one
def log_probability(theta,observables,err_observables,interpolators,flags,keys,
                    range_dict,Lstar_obs_info=None,Rcav_obs_info=None,
                    method='nearest',dist=150,ratios=None):
    lp = log_prior(theta,keys,range_dict,Lstar_obs_info=Lstar_obs_info,
                   Rcav_obs_info=Rcav_obs_info)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta,observables,err_observables,interpolators,flags,
                               method=method,ratios=ratios,dist=dist)
# - updated default one (previous one will be deprecated)
def log_probability_v2(theta,observables,err_observables,interpolators,flags,keys,
                    prior_dict,method='nearest',dist=150,ratios=None):
    lp = log_prior_v2(theta,keys,prior_dict)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta,observables,err_observables,interpolators,flags,
                               method=method,ratios=ratios,dist=dist)


# -  the Herbig one (very close to default one)
def log_probability_herbig(theta,observables,err_observables,interpolators,flags,keys,
                    range_dict,Lstar_obs_info=None,inc_obs_info=None,H100_obs_info=None,
                    method='nearest',
                    ratios=None):
    lp = log_prior_herbig(theta,keys,range_dict,Lstar_obs_info=Lstar_obs_info,
                                                inc_obs_info=inc_obs_info,
                                                H100_obs_info=H100_obs_info)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_herbig(theta,observables,err_observables,interpolators,flags,
                               method=method,ratios=ratios)

    
#--- log probability: Rc from Rco using the equation from Trapman et al. 2023
def log_probability_Rc(theta,fluxes,err_fluxes,interpolators,keys,
                        range_dict,Lstar_obs_info=None,Rco_obs_info=None,
                        method='nearest'):
    lp = log_prior_Rc(theta,keys,range_dict,Lstar_obs_info=Lstar_obs_info,
                       Rco_obs_info=Rco_obs_info)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta,fluxes,err_fluxes,interpolators,method=method)    
#####
        
       
       
