// learnfromdata's Railway services, as code (Railway Infrastructure as Code; replaces railway.toml).
// It owns the services built from this repo and the private apps' data volumes: the domains and
// every variable stay in the Railway dashboard. Taking a service or a volume out of this file
// deletes it on the next apply (a volume with its data). Production is the only environment and
// deploys main.
//
// Nothing applies on a push. After changing this file:
//   railway link --project 45caa4b3-ef57-49a1-9ffa-fbcde5f6cb9d --environment production
//   railway config plan     # what would change
//   railway config apply
import { defineRailway, github, project, service, volume } from "railway/iac";

export const partial = "learnfromdata";

export default defineRailway(() => {
  const region = "europe-west4-drams3a";
  const repo = (rootDirectory: string) =>
    github("dezwier/learnfromdata", { branch: "main", checkSuites: false, rootDirectory });

  // learnfromdata.ai, www. and private.learnfromdata.ai. The build context is the repo root so
  // the site can bundle artifacts/ and the private admin and rides apps.
  const web = service("learnfromdata-web", {
    source: repo("/"),
    build: {
      buildEnvironment: "V3",
      builder: "DOCKERFILE",
      dockerfilePath: "website/Dockerfile",
      watchPatterns: ["/website/**", "/artifacts/**", "/private/admin/**", "/private/rides/**"],
    },
    healthcheck: "/health",
    replicas: { [region]: 1 },
  });

  // A private app: private/<name> with its own Dockerfile, rebuilt only when its folder changes.
  const privateApp = (name: string, data?: ReturnType<typeof volume>) =>
    service(`private-${name}`, {
      source: repo(`/private/${name}`),
      build: {
        buildEnvironment: "V3",
        builder: "DOCKERFILE",
        dockerfilePath: "Dockerfile",
        watchPatterns: [`/private/${name}/**`],
      },
      replicas: { [region]: 1 },
      deploy: { restartPolicyMaxRetries: 5 },
      ...(data ? { volumeMounts: { "/data": data } } : {}),
    });
  // The private apps' data. Never remove one: the next apply would delete the volume and its data.
  const dataVolume = (name: string) =>
    volume(name, {
      alerts: { usage: { "80": {}, "95": {}, "100": {} } },
      allowOnlineResize: true,
      region,
      sizeMB: 500,
    });
  const bankData = dataVolume("bank-data");
  const accountingData = dataVolume("accounting-data");
  const codeData = dataVolume("code-data");

  // The project id pins the file to this project (deploy promote reads it too).
  return project("learnfromdata", {
    id: "45caa4b3-ef57-49a1-9ffa-fbcde5f6cb9d",
    variables: { managed: false },
    resources: [
      web,
      privateApp("auth"),
      privateApp("platform"),
      privateApp("bank", bankData),
      privateApp("accounting", accountingData),
      privateApp("code", codeData),
      bankData,
      accountingData,
      codeData,
    ],
  });
});
