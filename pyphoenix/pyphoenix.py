# This is a basic wrapper for PHOENIX for use for example in Jupyter Notebooks

import subprocess
import xmltodict
import pathlib
import sys
from IPython.display import clear_output
import platform
import glob
import urllib
import os
import stat

from pyphoenix.project import PROFILES, PhoenixProject, load_phoenix

class pyphoenix:
    bin_path=None
    have_bin=None
    use_gpu=None
    precision=None
    debug=None
    sfml=None
    tetm=None
    has_gpu=None
    gpu_id=None
    doprint=None
    
    def __init__(self,precision="fp32",use_gpu=True,gpu_id=0,sfml=False,tetm=False,system=None,hint_path=None,result_path=None,doprint=True,debug=False):
        self.precision=precision
        self.use_gpu=use_gpu
        if platform.system()=="Darwin":
            self.use_gpu=False
            print("Warning: GPU computation is not yet supported in PHOENIX for MacOS.")
        self.debug=debug
        self.sfml=sfml
        self.tetm=tetm
        self.system=system if system is not None else ("gptetm" if tetm else "gpscalar")
        self.has_gpu=self.check_gpu()
        self.gpu_id=gpu_id
        self.have_bin=False
        self.doprint=doprint
        if use_gpu and not self.has_gpu:
            print("Warning: GPU requested but GPU not detected, falling back to CPU simulation.")
        if result_path is None:
            os.makedirs("phoenix_tmp", exist_ok=True)
            itmp=0
            tmpdir=os.path.join("phoenix_tmp",str(itmp))
            while os.path.isdir(tmpdir):
                itmp=itmp+1
                tmpdir=os.path.join("phoenix_tmp",str(itmp))

            self.result_path=os.path.abspath(tmpdir)
        else:
            self.result_path=os.path.abspath(result_path)
        if hint_path is None:
            if "PHOENIX_PATH" in os.environ:
                path=os.path.abspath(os.environ["PHOENIX_PATH"])
                self.find_binary(path)
            else:
                self.find_binary(os.path.abspath("../.."))                
        else:
            self.find_binary(os.path.abspath(hint_path))

       

    def check_gpu(self):
        try:
            c=subprocess.check_output(['nvidia-smi',"-x","-q"])
            data_dict = xmltodict.parse(c)
            if int(data_dict["nvidia_smi_log"]["attached_gpus"])>0:
                return True
        except:
            return False

    def get_result_path(self):
        return self.result_path

    def find_binary(self,hint_path):
        # The binary is "PHOENIX", or "PHOENIX_GUI" when built with the SFML GUI.
        binname=os.path.join(os.path.join(os.path.abspath(hint_path),"**"),"PHOENIX")
        if self.sfml:
            binname=binname+"_GUI"
        if self.debug:
            print("searching for ",binname)
        binname2=binname
        if platform.system()=="Windows":
            binname2=binname2+".exe"
        re=glob.glob(binname2, recursive = True)
        found=False
        for e in re:
            runstring=e+" --help"
            if self.debug:
                print("trying to run",runstring)
            env = os.environ.copy()
            if not "LD_LIBRARY_PATH" in env:
                env["LD_LIBRARY_PATH"]=""
            env["LD_LIBRARY_PATH"]=env["LD_LIBRARY_PATH"]+":"+os.path.dirname(e)
            try:
                process = subprocess.Popen(runstring.split(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,env=env, universal_newlines = True)
                self.stdout, self.stderr = process.communicate()
                if process.returncode==0:
                    found=True
                    if self.debug:
                        print("Binary found at",e)
                    self.bin_path=e
                    self.have_bin=True
            except:
                pass
        if not found:
            plat=platform.system()
            print("Warning: no working binary of PHOENIX found, trying to download suitable binary from last release from Github for",plat,platform.machine(),". This probably won't work because your system might be missing dependencies to run this binary.")
            baseurl="https://github.com/Schumacher-Group-UPB/PHOENIX/releases/download/"
            tag="latest"
            # The release asset name, exactly as .github/workflows/release-*.yml
            # uploads it: "PHOENIX_GUI" / "PHOENIX", with ".exe" on Windows. The
            # extension is what keeps the two platforms' assets from colliding.
            binname2=os.path.basename(binname)
            if platform.system()=="Windows":
                binname2=binname2+".exe"
            url=baseurl+"/"+tag+"/"+binname2
            if self.debug:
                print("Trying to download",url)
            downloaded=False
            os.makedirs(self.result_path, exist_ok=True)
            binpath=os.path.join(self.result_path, binname2)
                
            try:
                ret=urllib.request.urlretrieve(url,binpath)
                downloaded=True
            except:
                print("Error downloading",url,"to",binpath)
                print("Please consult https://github.com/Schumacher-Group-UPB/PHOENIX. You can open an issue at https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new.")
            if downloaded:
                f = pathlib.Path(binpath)
                f.chmod(f.stat().st_mode | stat.S_IEXEC)
                cmd=binpath+" --help"
                print("Trying to run the downloaded binary (",cmd,")")
                try:    
                    process = subprocess.Popen(cmd.split(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines = True)
                    self.stdout, self.stderr = process.communicate()
                    if process.returncode==0:
                        if self.debug:
                            print("Binary found at",binpath)
                        self.bin_path=binpath
                        self.have_bin=True
                except:
                    print("Downloaded binary is not working on your computer. Please consult https://github.com/Schumacher-Group-UPB/PHOENIX. You can open an issue at https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new.")
            
                
    def _append_project_export(self,runstring,save_phoenix):
        # Build the trailing `--project export [<path>] [profile <p>]` of a
        # runstring so the *binary* writes the .phoenix at end-of-run. Delegating
        # keeps Python and C++ from ever diverging on the format; the caller can
        # then analyse the result with load_phoenix().
        #
        # save_phoenix is interpreted as:
        #   save_phoenix is True            -> default path + default profile (full)
        #   save_phoenix == "full" | "config+state" | "config-only"
        #                                   -> profile only, default path
        #   save_phoenix == "<path>"         -> explicit path, default profile
        #   save_phoenix == ("<path>", "<profile>") -> explicit path + profile
        tokens=["--project","export"]
        value=save_phoenix
        if value is True:
            pass
        elif isinstance(value,(tuple,list)) and len(value)==2:
            path,prof=value
            if path:
                tokens.append(str(path))
            if prof in PROFILES:
                tokens+=["profile",prof]
        else:
            value=str(value)
            if value in PROFILES:
                tokens+=["profile",value]
            else:
                tokens.append(value)
        return runstring+" "+" ".join(tokens)

    def build_runstring(self,config,save_phoenix=None):
        """Serialise a config dict to the ``--system``/``--envelope`` CLI.

        System parameters are supplied inline after the system name
        (``config["system"]`` = ``["gpscalar", "gamma_c", 0.005, ...]``);
        envelope slots are one ``--envelope <slot> <args...>`` block each,
        either a single flat list or a list of blocks. All other keys emit the
        generic ``--<key> <values...>`` form (grid/time/output/backend/...).
        """
        runstring=self.bin_path or "PHOENIX"
        cfg=dict(config)
        # System selection. `config["system"]` carries the name/path plus inline
        # `<param> <value>` pairs and wins over the instance default:
        #   config["system"] = ["gpscalar", "gamma_c", 0.005, "g_c", 2e-6]
        # With no `system` key the instance's system is selected with defaults.
        system=cfg.pop("system",None)
        envelopes=cfg.pop("envelope",None)
        if system is None:
            runstring=runstring+" --system "+str(self.system)
        elif isinstance(system,(list,tuple)):
            runstring=runstring+" --system"
            for e in system:
                runstring=runstring+" "+str(e)
        else:
            runstring=runstring+" --system "+str(system)
        for k in cfg:
            # Output/FFT cadence: these take the unit-aware grammar
            #   --output [every <X> [it|ps|s]] <keys...>
            #   --fft    [every <X> [it|ps|s]]
            # A dict value {every, unit, keys} is the structured form; a list is
            # passed through as raw tokens.
            if k=="output":
                runstring=runstring+" --output"
                v=cfg[k]
                if isinstance(v,dict):
                    if v.get("every") is not None:
                        runstring=runstring+" every "+str(v["every"])
                        if v.get("unit") is not None:
                            runstring=runstring+" "+str(v["unit"])
                    keys=v.get("keys")
                    if keys is not None:
                        for e in (keys if isinstance(keys,(list,tuple)) else [keys]):
                            runstring=runstring+" "+str(e)
                elif isinstance(v,(list,tuple)):
                    for e in v:
                        runstring=runstring+" "+str(e)
                else:
                    runstring=runstring+" "+str(v)
                continue
            if k=="fft":
                runstring=runstring+" --fft"
                v=cfg[k]
                if isinstance(v,dict):
                    if v.get("every") is not None:
                        runstring=runstring+" every "+str(v["every"])
                        if v.get("unit") is not None:
                            runstring=runstring+" "+str(v["unit"])
                elif isinstance(v,(list,tuple)):
                    for e in v:
                        runstring=runstring+" "+str(e)
                elif v is not None and v is not True:
                    runstring=runstring+" "+str(v)
                continue
            runstring=runstring+" --"+str(k)
            if isinstance(cfg[k],list):
                for e in cfg[k]:
                    runstring=runstring+" "+str(e)
            else:
                runstring=runstring+" "+str(cfg[k])
        # Envelope slots. `envelopes` is either one flat block
        #   ["pulse", 1, "add", "width", 10, 10]
        # or a list of blocks (one `--envelope <slot> ...` per block):
        #   [["pulse", ...], ["pump", ...]]
        if envelopes is not None:
            blocks=envelopes
            if blocks and not isinstance(blocks[0],(list,tuple)):
                blocks=[blocks]
            for block in blocks:
                runstring=runstring+" --envelope"
                for e in block:
                    runstring=runstring+" "+str(e)
        runstring=runstring+" --path "+self.result_path
        runstring=runstring+" --path ."
        if not self.sfml:
            runstring=runstring+" -nosfml"
        # Device precision is a runtime choice, not a build-time one.
        if self.precision:
            runstring=runstring+" --precision "+str(self.precision)
        if save_phoenix is not None:
            runstring=self._append_project_export(runstring,save_phoenix)
        return runstring

    def run(self,config,save_phoenix=None):
        if not self.have_bin:
            print("PHOENIX binary is missing. Please consult https://github.com/Schumacher-Group-UPB/PHOENIX. You can open an issue at https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new.")
            return
        os.makedirs(self.result_path, exist_ok=True)
        runstring=self.build_runstring(config,save_phoenix=save_phoenix)

        if self.debug:
            print(runstring)

        env = os.environ.copy()
        if not "LD_LIBRARY_PATH" in env:
            env["LD_LIBRARY_PATH"]=""
        env["LD_LIBRARY_PATH"]=env["LD_LIBRARY_PATH"]+":"+os.path.dirname(self.bin_path)
        env["CUDA_VISIBLE_DEVICES"]=str(self.gpu_id)
        
        process = subprocess.Popen(runstring.split(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,env=env, universal_newlines = True)
        out_block=[]
        if self.doprint:
            for line in process.stdout:
                if self.debug:
                    print(line)
                else:
                    if line.find("T =")>=0 or line.find("Progress:")>=0 or line.find("Current System:")>=0 or line.find("Runtime:")>=0 or line.find("Time per ps:")>=0:
                        out_block.append(line)
                    if line.find("Time per ps:")>=0:
                        clear_output(wait=True)
                        for l in out_block:
                            sys.stdout.write(l)
                        out_block=[]
        self.stdout, self.stderr = process.communicate()
        if process.returncode!=0:
            print("Something went wrong. Please consult https://github.com/Schumacher-Group-UPB/PHOENIX. You can open an issue at https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new.")
            print("Please check the error output:")
            print(self.stderr)
    
    
