"""Run subprocess."""

import os
import subprocess


def run_subprocess(cmd: str, env: dict = None, cwd: str = None):
    """Run subprocess.

    :param cmd: Command to execute.
    :param env: Mapping of environment variables for subprocess.
    :param cwd: Subprocess working directory.
    """
    if env is None:
        env = {}
    merged_env = {**os.environ, **env}
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, shell=True,
                               env=merged_env, cwd=cwd)
    while True:
        line = process.stdout.readline()
        line = str(line, 'utf-8')[:-1]
        if line != '':
            print(line)
        if line == '' and process.poll() is not None:
            break
    if process.returncode != 0:
        raise Exception("Non zero return code: %d" % process.returncode)

    print('Subprocess exited with return code 0.')
